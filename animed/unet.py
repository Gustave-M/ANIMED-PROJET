"""U-Net 2D from scratch — chapitre 1 du cours (voir cours/01_unet/)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Leçon 1.1 — cours/01_unet/1.1_double_conv.md
# ---------------------------------------------------------------------------
class DoubleConv(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x 2. Conserve H et W."""

    def __init__(self, in_ch: int, out_ch: int, mid_ch: int | None = None):
        super().__init__()
        if mid_ch is None:
            mid_ch = out_ch
        self.block = nn.Sequential(nn.Conv2d(in_ch, mid_ch, kernel_size=(3,3), padding=1, bias=False),
        nn.BatchNorm2d(mid_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(mid_ch, out_ch, kernel_size=(3,3), padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True)
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
       return self.block(x) 

# ---------------------------------------------------------------------------
# Leçon 1.2 — cours/01_unet/1.2_down.md
# ---------------------------------------------------------------------------
class Down(nn.Module):
    """MaxPool 2x2 puis DoubleConv. Divise H et W par 2."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


# ---------------------------------------------------------------------------
# Leçon 1.3 — cours/01_unet/1.3_up.md
# ---------------------------------------------------------------------------
class Up(nn.Module):
    """Up-conv 2x2, alignement sur la skip connection, concaténation, DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch//2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = self.up(x)
        diff_h = skip.shape[-2] - up.shape[-2]
        diff_w = skip.shape[-1] - up.shape[-1]
        pad = F.pad(up, (diff_w//2, diff_w-diff_w//2, diff_h//2, diff_h-diff_h//2))
        cat = torch.cat([skip, pad], dim=1)
        return self.conv(cat)

# ---------------------------------------------------------------------------
# Leçon 1.4 — cours/01_unet/1.4_unet.md
# ---------------------------------------------------------------------------
class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, n_classes: int = 5, base: int = 64, p_drop: float = 0.5):
        super().__init__()
        # TODO: self.inc, self.down1..4, self.dropout, self.up1..4, self.outc
        self.inc = DoubleConv(in_channels, base)

        self.down1 = Down(base, 2*base)
        self.down2 = Down(2*base, 4*base)
        self.down3 = Down(4*base, 8*base)
        self.down4 = Down(8*base, 16*base)

        self.dropout = nn.Dropout2d(p_drop)
       
        self.up1 = Up(16*base, 8*base)
        self.up2 = Up(8*base, 4*base)
        self.up3 = Up(4*base, 2*base)
        self.up4 = Up(2*base, base)
       
        self.outc = nn.Conv2d(base, n_classes, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x6  = self.dropout(x5)
        
        y1 = self.up1(x6, x4)
        y2 = self.up2(y1, x3)
        y3 = self.up3(y2, x2)
        y4 = self.up4(y3, x1)
        
        y5 = self.dropout(y4)

        return self.outc(y5)

# ---------------------------------------------------------------------------
# Leçon 1.5 — cours/01_unet/1.5_mc_dropout.md
# ---------------------------------------------------------------------------
def enable_mc_dropout(model: nn.Module) -> nn.Module:
    """Mode d'inférence pour TTD : tout en eval, sauf les couches de dropout."""
    model = model.eval()
    for mod in model.modules():
        if isinstance(mod, nn.Dropout2d):
            mod.train()
    return model



