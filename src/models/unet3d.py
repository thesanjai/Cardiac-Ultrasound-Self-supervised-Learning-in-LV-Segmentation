import torch
import torch.nn as nn
import torch.nn.functional as F


class SCSE3D(nn.Module):
    """3D Concurrent Spatial and Channel Squeeze-and-Excitation."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(4, channels // reduction)
        self.cse = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv3d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.sse = nn.Sequential(
            nn.Conv3d(channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.cse(x) + x * self.sse(x)


class ResidualUnit3D(nn.Module):
    """3D Residual Unit: (Conv3d -> InstanceNorm3d -> PReLU) x 2 + residual skip."""

    def __init__(self, in_channels: int, out_channels: int, use_scse: bool = False):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.PReLU(num_parameters=out_channels),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.PReLU(num_parameters=out_channels),
        )
        self.scse = SCSE3D(out_channels) if use_scse else nn.Identity()
        self.skip = (
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scse(self.conv_block(x)) + self.skip(x)


class MedNeXtBlock3D(nn.Module):
    """
    Lightweight MedNeXt-style 3D inverted-bottleneck depthwise-separable block
    (3x3x3 depthwise -> InstanceNorm3d -> 1x1x1 expand -> GELU -> 1x1x1 project + residual).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        exp_ratio: int = 2,
        use_scse: bool = False,
    ):
        super().__init__()
        self.proj_in = (
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )
        mid = out_channels * exp_ratio
        self.block = nn.Sequential(
            nn.Conv3d(
                out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False
            ),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.Conv3d(out_channels, mid, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv3d(mid, out_channels, kernel_size=1, bias=False),
        )
        self.scse = SCSE3D(out_channels) if use_scse else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x)
        return h + self.scse(self.block(h))


class EncoderStage3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        use_scse: bool = False,
        use_mednext: bool = False,
    ):
        super().__init__()
        block_cls = MedNeXtBlock3D if use_mednext else ResidualUnit3D
        layers = [block_cls(in_channels, out_channels, use_scse=use_scse)]
        for _ in range(num_blocks - 1):
            layers.append(block_cls(out_channels, out_channels, use_scse=use_scse))
        self.stage = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage(x)


class SimLVSegResUNet3D(nn.Module):
    """
    5-stage Residual 3D U-Net following SimLVSeg (Maani et al., 2024),
    with optional 3D scSE attention, MedNeXt blocks, and Deep Supervision.
    Outputs raw logits of shape (B, out_channels, F, H, W) — or a tuple of
    (out, aux_d2, aux_d3) during training when deep_supervision=True.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: tuple[int, ...] = (16, 32, 64, 128, 256),
        blocks_per_stage: tuple[int, ...] = (2, 3, 4, 6, 3),
        use_scse: bool = False,
        use_mednext: bool = False,
        deep_supervision: bool = False,
    ):
        super().__init__()
        self.deep_supervision = deep_supervision
        c1, c2, c3, c4, c5 = channels
        b1, b2, b3, b4, b5 = blocks_per_stage

        self.enc1 = EncoderStage3D(in_channels, c1, b1, use_scse=use_scse, use_mednext=use_mednext)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.enc2 = EncoderStage3D(c1, c2, b2, use_scse=use_scse, use_mednext=use_mednext)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.enc3 = EncoderStage3D(c2, c3, b3, use_scse=use_scse, use_mednext=use_mednext)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.enc4 = EncoderStage3D(c3, c4, b4, use_scse=use_scse, use_mednext=use_mednext)
        self.pool4 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.bottleneck = EncoderStage3D(c4, c5, b5, use_scse=use_scse, use_mednext=use_mednext)

        self.up4 = nn.ConvTranspose3d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = ResidualUnit3D(c4 * 2, c4, use_scse=use_scse)

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ResidualUnit3D(c3 * 2, c3, use_scse=use_scse)

        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResidualUnit3D(c2 * 2, c2, use_scse=use_scse)

        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResidualUnit3D(c1 * 2, c1, use_scse=use_scse)

        self.out_conv = nn.Conv3d(c1, out_channels, kernel_size=1)

        if deep_supervision:
            self.aux_conv2 = nn.Conv3d(c2, out_channels, kernel_size=1)
            self.aux_conv3 = nn.Conv3d(c3, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor):
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))
        s4 = self.enc4(self.pool3(s3))
        b = self.bottleneck(self.pool4(s4))

        d4 = self.dec4(torch.cat([s4, self.up4(b)], dim=1))
        d3 = self.dec3(torch.cat([s3, self.up3(d4)], dim=1))
        d2 = self.dec2(torch.cat([s2, self.up2(d3)], dim=1))
        d1 = self.dec1(torch.cat([s1, self.up1(d2)], dim=1))
        out = self.out_conv(d1)

        if self.deep_supervision and self.training:
            target_size = x.shape[2:]
            aux2 = F.interpolate(
                self.aux_conv2(d2), size=target_size, mode="trilinear", align_corners=False
            )
            aux3 = F.interpolate(
                self.aux_conv3(d3), size=target_size, mode="trilinear", align_corners=False
            )
            return out, aux2, aux3

        return out
