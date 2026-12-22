import torch
import torch.nn as nn


class ResidualUnit3D(nn.Module):
    """3D Residual Unit: (Conv3d -> InstanceNorm3d -> PReLU) x 2 + residual skip."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.PReLU(num_parameters=out_channels),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.PReLU(num_parameters=out_channels),
        )
        self.skip = (
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_block(x) + self.skip(x)


class EncoderStage3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_blocks: int):
        super().__init__()
        layers = [ResidualUnit3D(in_channels, out_channels)]
        for _ in range(num_blocks - 1):
            layers.append(ResidualUnit3D(out_channels, out_channels))
        self.stage = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage(x)


class SimLVSegResUNet3D(nn.Module):
    """
    5-stage Residual 3D U-Net following SimLVSeg (Maani et al., 2024).
    Outputs raw logits of shape (B, out_channels, F, H, W).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: tuple[int, ...] = (16, 32, 64, 128, 256),
        blocks_per_stage: tuple[int, ...] = (2, 3, 4, 6, 3),
    ):
        super().__init__()
        c1, c2, c3, c4, c5 = channels
        b1, b2, b3, b4, b5 = blocks_per_stage

        self.enc1 = EncoderStage3D(in_channels, c1, b1)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.enc2 = EncoderStage3D(c1, c2, b2)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.enc3 = EncoderStage3D(c2, c3, b3)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.enc4 = EncoderStage3D(c3, c4, b4)
        self.pool4 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.bottleneck = EncoderStage3D(c4, c5, b5)

        self.up4 = nn.ConvTranspose3d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = ResidualUnit3D(c4 * 2, c4)

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ResidualUnit3D(c3 * 2, c3)

        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResidualUnit3D(c2 * 2, c2)

        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResidualUnit3D(c1 * 2, c1)

        self.out_conv = nn.Conv3d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))
        s4 = self.enc4(self.pool3(s3))
        b = self.bottleneck(self.pool4(s4))

        d4 = self.dec4(torch.cat([s4, self.up4(b)], dim=1))
        d3 = self.dec3(torch.cat([s3, self.up3(d4)], dim=1))
        d2 = self.dec2(torch.cat([s2, self.up2(d3)], dim=1))
        d1 = self.dec1(torch.cat([s1, self.up1(d2)], dim=1))
        return self.out_conv(d1)
