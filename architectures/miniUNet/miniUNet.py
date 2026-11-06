
import torch
import torch.nn as nn
import torch.nn.functional as F

class MiniUNet2D(nn.Module):
    '''Small 2D U-Net for segmentation (in_channels = number of modalities, out_channels = number of classes).
    dropout: Dropout2d probability at the end of each conv block (0 = no dropout).'''
    def __init__(self, in_channels=3, out_channels=1, base=16, dropout=0.0):
        super().__init__()
        def block(i, o):  # dropout appended last: checkpoints saved before it was added still load
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Dropout2d(dropout))
        self.enc1, self.enc2 = block(in_channels, base), block(base, base * 2)
        self.bottleneck = block(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2); self.dec2 = block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2);     self.dec1 = block(base * 2, base)
        self.out = nn.Conv2d(base, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); b = self.bottleneck(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)
