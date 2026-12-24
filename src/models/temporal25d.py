import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


class TemporalChannelAttention(nn.Module):
    """
    Lightweight temporal-channel attention stem for 2.5D frame stacks (B, F, H, W).
    Learns inter-frame motion gating + spatial-temporal refinement before the 2D encoder.
    """

    def __init__(self, num_frames: int):
        super().__init__()
        mid = max(4, num_frames // 2)
        self.frame_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_frames, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, num_frames, kernel_size=1),
            nn.Sigmoid(),
        )
        self.temporal_mix = nn.Sequential(
            nn.Conv2d(num_frames, num_frames, kernel_size=3, padding=1, groups=1, bias=False),
            nn.BatchNorm2d(num_frames),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = x * self.frame_gate(x)
        return x + self.temporal_mix(gated)


class TemporalStackUnetPP(nn.Module):
    """
    2.5D Temporal-Stack U-Net++ (or U-Net for mit_b* encoders) for LV Segmentation.
    Takes a temporal window of `in_channels` frames centered on the target frame:
      x: (B, F, H, W) where H=W=112.
    - When `img_size == 128` (default): reflect-pads 112x112 -> 128x128 and crops back.
    - When `img_size >= 224` (e.g. 224 for ConvNeXtV2 / Swin-Tiny): bicubic-upsamples
      112x112 -> img_size x img_size, runs the encoder-decoder, and bilinearly
      downsamples logits back to (H, W) = (112, 112).
    """

    def __init__(
        self,
        encoder_name: str = "tu-convnext_small.fb_in22k_ft_in1k",
        encoder_weights: bool | str | None = True,
        in_channels: int = 7,
        out_channels: int = 1,
        use_temporal_attn: bool = False,
        decoder_attention_type: str | None = None,
        img_size: int = 128,
    ):
        super().__init__()
        if img_size % 32 != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by 32")
        self.img_size = img_size
        self.stem = TemporalChannelAttention(in_channels) if use_temporal_attn else nn.Identity()

        if encoder_weights and encoder_name.startswith("tu-"):
            weights = True
        elif encoder_weights is True and not encoder_name.startswith("tu-"):
            weights = "imagenet"
        else:
            weights = encoder_weights

        # mit_b* (SegFormer) encoders are supported by smp.Unet, not smp.UnetPlusPlus
        net_cls = smp.Unet if encoder_name.startswith("mit_") else smp.UnetPlusPlus
        self.net = net_cls(
            encoder_name=encoder_name,
            encoder_weights=weights,
            in_channels=in_channels,
            classes=out_channels,
            decoder_attention_type=decoder_attention_type,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x = self.stem(x)
        if self.img_size == 128 and h == 112 and w == 112:
            x_pad = F.pad(x, (8, 8, 8, 8), mode="reflect")
            out_pad = self.net(x_pad)
            return out_pad[:, :, 8:-8, 8:-8]

        x_up = F.interpolate(
            x, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False
        )
        out_up = self.net(x_up)
        return F.interpolate(out_up, size=(h, w), mode="bilinear", align_corners=False)
