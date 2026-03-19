import torch.nn as nn


class ConvGNReLU(nn.Module):
    """Conv -> GroupNorm -> ReLU. Reflection padding for k=3 to avoid border artifacts."""

    def __init__(self, c_in, c_out, k=3, s=1, p=1, groups=32):
        super().__init__()
        self.pad = nn.ReflectionPad2d(p) if (k == 3 and p > 0) else nn.Identity()
        self.conv = nn.Conv2d(
            c_in, c_out, k, s,
            padding=0 if (k == 3 and p > 0) else p,
            bias=False,
        )
        self.gn = nn.GroupNorm(num_groups=min(groups, c_out), num_channels=c_out)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.gn(self.conv(self.pad(x))))


class ResBlockGN(nn.Module):
    """Simple residual block with GroupNorm: 1x1 -> 3x3 -> proj -> GN -> +skip -> ReLU"""

    def __init__(self, c, bottleneck_ratio=2, groups=32):
        super().__init__()
        mid = max(8, c // bottleneck_ratio)
        self.conv1 = ConvGNReLU(c, mid, k=1, s=1, p=0, groups=groups)
        self.conv2 = ConvGNReLU(mid, mid, k=3, s=1, p=1, groups=groups)
        self.proj = nn.Conv2d(mid, c, 1, 1, 0, bias=False)
        self.gn3 = nn.GroupNorm(num_groups=min(groups, c), num_channels=c)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        out = self.gn3(self.proj(out))
        return self.act(out + x)


class DecodeBlock(nn.Module):
    """One reverse block: optional ConvTranspose2d upsample, two ConvGNReLU, residual skip."""

    def __init__(self, in_ch, out_ch, upsample: bool, groups=32):
        super().__init__()
        self.upsample = None
        if upsample:
            self.upsample = nn.ConvTranspose2d(
                in_ch, out_ch, kernel_size=2, stride=2, bias=False
            )
            in_for_main = out_ch
        else:
            self.upsample = None
            in_for_main = in_ch

        self.conv1 = ConvGNReLU(in_for_main, out_ch, k=3, s=1, p=1, groups=groups)
        self.conv2 = ConvGNReLU(out_ch, out_ch, k=3, s=1, p=1, groups=groups)

        if upsample:
            self.skip = nn.Identity()
        else:
            if in_ch == out_ch:
                self.skip = nn.Identity()
            else:
                self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, bias=False)

    def forward(self, x):
        if self.upsample is not None:
            x = self.upsample(x)
        identity = x if isinstance(self.skip, nn.Identity) else self.skip(x)
        out = self.conv2(self.conv1(x))
        return out + identity
