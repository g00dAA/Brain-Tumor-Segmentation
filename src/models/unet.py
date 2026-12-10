"""Plain CNN U-Net (Ronneberger et al., 2015), written from scratch as a real baseline.

Four down/up-sampling stages, double 3x3 conv + BatchNorm + ReLU per stage, transposed-conv
upsampling and skip connections by concatenation. With base width 20 it has 3,034,141 parameters,
about the same as the Swin-Unet (3.05M).
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Sequential):
    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, in_ch=3, num_class=1, base=20, depth=4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]  # e.g. 20, 40, 80, 160, 320
        self.down = nn.ModuleList([DoubleConv(in_ch, chs[0])] +
                                  [DoubleConv(chs[i], chs[i + 1]) for i in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([DoubleConv(2 * chs[i], chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], num_class, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            if i > 0:
                x = self.pool(x)
            x = block(x)
            skips.append(x)
        skips.pop()  # the bottleneck output is not a skip
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)
