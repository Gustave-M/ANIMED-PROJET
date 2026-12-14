"""
SegUNet2D — 4-level UNet with residual blocks and additive attention gates.

Architecture:
  Encoder:     enc1 → pool → enc2 → pool → enc3 → pool → enc4 → pool → bottleneck
  Decoder:     up4 + AttGate(skip4) + dec4 → ... → up1 + AttGate(skip1) + dec1
  Output:      1×1 conv → out_channels logits

References:
  - He et al. 2016 (Deep Residual Learning)
  - Oktay et al. 2018 (Attention U-Net)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Two conv3×3 with BN+ReLU and a residual shortcut."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.drop  = nn.Dropout2d(dropout)
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.drop(self.bn2(self.conv2(out)))
        return F.relu(out + self.shortcut(x), inplace=True)


class AttentionGate(nn.Module):
    """
    Additive soft attention gate (Oktay et al. 2018).
    g = gating signal (from decoder), x = skip connection (from encoder).
    """

    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.W_g  = nn.Conv2d(f_g, f_int, 1, bias=True)
        self.W_x  = nn.Conv2d(f_l, f_int, 1, bias=False)
        self.psi  = nn.Sequential(nn.Conv2d(f_int, 1, 1, bias=True), nn.Sigmoid())

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # upsample g to match x spatial size if needed
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False)
        alpha = self.psi(F.relu(self.W_g(g) + self.W_x(x), inplace=True))
        return x * alpha


def _up(in_ch: int, out_ch: int) -> nn.Sequential:
    """Bilinear upsample ×2 followed by a 1×1 conv to halve channels."""
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        nn.Conv2d(in_ch, out_ch, 1, bias=False),
        nn.BatchNorm2d(out_ch),
    )


class SegUNet2D(nn.Module):
    """
    4-level residual attention UNet for 2-D medical image segmentation.

    Parameters
    ----------
    in_channels  : number of input channels (from dataset config)
    out_channels : number of output classes (from dataset config)
    base         : base filter count — channels grow as [b, 2b, 4b, 8b, 16b]
                   base=16  -> ~2.6 M params  (recommended for small datasets)
                   base=32  -> ~10 M params
    dropout      : Dropout2d probability applied inside every ResBlock
    attention    : enable additive attention gates on skip connections
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base: int = 16,
        dropout: float = 0.3,
        attention: bool = True,
    ):
        super().__init__()
        b = base
        self.attention = attention

        # ---- Encoder ----
        self.enc1 = ResBlock(in_channels,  b,    dropout)
        self.enc2 = ResBlock(b,            b*2,  dropout)
        self.enc3 = ResBlock(b*2,          b*4,  dropout)
        self.enc4 = ResBlock(b*4,          b*8,  dropout)
        self.bottleneck = ResBlock(b*8,    b*16, dropout)

        self.pool = nn.MaxPool2d(2)

        # ---- Decoder upsampling projections ----
        self.up4 = _up(b*16, b*8)
        self.up3 = _up(b*8,  b*4)
        self.up2 = _up(b*4,  b*2)
        self.up1 = _up(b*2,  b)

        # ---- Attention gates ----
        if attention:
            self.att4 = AttentionGate(f_g=b*8,  f_l=b*8,  f_int=b*4)
            self.att3 = AttentionGate(f_g=b*4,  f_l=b*4,  f_int=b*2)
            self.att2 = AttentionGate(f_g=b*2,  f_l=b*2,  f_int=b)
            self.att1 = AttentionGate(f_g=b,    f_l=b,    f_int=b//2)

        # ---- Decoder residual blocks (input = upsampled + skip, so 2× channels) ----
        self.dec4 = ResBlock(b*16, b*8,  dropout)
        self.dec3 = ResBlock(b*8,  b*4,  dropout)
        self.dec2 = ResBlock(b*4,  b*2,  dropout)
        self.dec1 = ResBlock(b*2,  b,    dropout)

        # ---- Output head ----
        self.out_conv = nn.Conv2d(b, out_channels, 1)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))
        bot = self.bottleneck(self.pool(s4))

        # Decoder
        d4 = self.up4(bot)
        if self.attention:
            s4 = self.att4(d4, s4)
        d4 = self.dec4(torch.cat([d4, s4], dim=1))

        d3 = self.up3(d4)
        if self.attention:
            s3 = self.att3(d3, s3)
        d3 = self.dec3(torch.cat([d3, s3], dim=1))

        d2 = self.up2(d3)
        if self.attention:
            s2 = self.att2(d2, s2)
        d2 = self.dec2(torch.cat([d2, s2], dim=1))

        d1 = self.up1(d2)
        if self.attention:
            s1 = self.att1(d1, s1)
        d1 = self.dec1(torch.cat([d1, s1], dim=1))

        return self.out_conv(d1)
