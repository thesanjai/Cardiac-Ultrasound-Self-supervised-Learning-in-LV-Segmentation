import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


class TemporalStackUnetPP(nn.Module):
    """
    2.5D Temporal-Stack U-Net++ for Left Ventricle Segmentation.
    Takes a temporal window of `in_channels` frames centered on the target frame:
      x: (B, F, H, W) where H=W=112.
    Reflect-pads 112x112 -> 128x128 (divisible by 32 without any interpolation blur),
    runs an ImageNet-pretrained U-Net++ encoder-decoder, and crops back to 112x112.
    """

    def __init__(
        self,
        encoder_name: str = "tu-convnext_small.fb_in22k_ft_in1k",
        encoder_weights: bool | str | None = True,
        in_channels: int = 7,
        out_channels: int = 1,
    ):
        super().__init__()
        weights = True if (encoder_weights and encoder_name.startswith("tu-")) else encoder_weights
        self.net = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=weights,
            in_channels=in_channels,
            classes=out_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F, 112, 112) -> pad 8 px on each side -> (B, F, 128, 128)
        x_pad = F.pad(x, (8, 8, 8, 8), mode="reflect")
        out_pad = self.net(x_pad)
        return out_pad[:, :, 8:-8, 8:-8]
