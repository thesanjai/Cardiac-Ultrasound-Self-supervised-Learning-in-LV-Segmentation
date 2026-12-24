import math
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class SimLVSegSuperImage(nn.Module):
    """
    2D Super Image (SI) video segmentation model.
    Rearranges a clip (B, C, F, H, W) into a grid image (B, C, grid*H, grid*W)
    where grid = int(sqrt(F)), runs a strong ImageNet/FCMAE-pretrained 2D U-Net,
    and rearranges back to (B, out_channels, F, H, W).
    """

    def __init__(
        self,
        encoder_name: str = "tu-convnext_small.fb_in22k_ft_in1k",
        encoder_weights: str | None = "imagenet",
        in_channels: int = 3,
        out_channels: int = 1,
        num_frames: int = 16,
        decoder_attention_type: str | None = None,
    ):
        super().__init__()
        grid = int(math.isqrt(num_frames))
        if grid * grid != num_frames:
            raise ValueError(f"num_frames ({num_frames}) must be a perfect square (e.g. 9, 16, 25)")
        self.num_frames = num_frames
        self.grid = grid

        weights = True if (encoder_weights and encoder_name.startswith("tu-")) else encoder_weights
        self.net = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=weights,
            in_channels=in_channels,
            classes=out_channels,
            decoder_attention_type=decoder_attention_type,
        )

    def clip_to_super_image(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, H, W) -> (B, C, grid*H, grid*W)
        b, c, f, h, w = x.shape
        g = self.grid
        x = x.view(b, c, g, g, h, w)
        x = x.permute(0, 1, 2, 4, 3, 5).contiguous()
        return x.view(b, c, g * h, g * w)

    def super_image_to_clip(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        # x: (B, C, grid*H, grid*W) -> (B, C, F, H, W)
        b, c, _, _ = x.shape
        g = self.grid
        x = x.view(b, c, g, h, g, w)
        x = x.permute(0, 1, 2, 4, 3, 5).contiguous()
        return x.view(b, c, g * g, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, _, h, w = x.shape
        si = self.clip_to_super_image(x)
        out_si = self.net(si)
        return self.super_image_to_clip(out_si, h, w)
