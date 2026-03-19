import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvGNReLU, ResBlockGN


class OCE(nn.Module):
    """Deterministic One-Class Embedding: ConvGNReLU -> ResBlockGN -> 1x1 conv."""

    def __init__(self, c_in: int, emb_dim: int = 512, groups: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            ConvGNReLU(c_in, emb_dim, 3, 1, 1, groups=groups),
            ResBlockGN(emb_dim, groups=groups),
            nn.Conv2d(emb_dim, emb_dim, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, fused_feats):
        phi = self.net(fused_feats)
        return phi


class LatentOCE(nn.Module):
    """VAE-style OCE: shared trunk -> mu/logvar heads -> reparameterization."""

    def __init__(self, c_in: int, emb_dim: int = 512, groups: int = 32):
        super().__init__()
        self.trunk = nn.Sequential(
            ConvGNReLU(c_in, emb_dim, 3, 1, 1, groups=groups),
            ResBlockGN(emb_dim, groups=groups),
        )
        self.mu_head = nn.Conv2d(emb_dim, emb_dim, kernel_size=1, stride=1, padding=0)
        self.logvar_head = nn.Conv2d(emb_dim, emb_dim, kernel_size=1, stride=1, padding=0)

    def forward(self, fused_feats):
        h = self.trunk(fused_feats)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + std * eps
        return z, mu, logvar


class _MFFBase(nn.Module):
    """Shared MFF (Multi-Feature Fusion) alignment layers."""

    def __init__(self, mff_ch=256, groups=32):
        super().__init__()
        self.align_L2 = nn.Sequential(
            nn.Conv2d(512, mff_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.GroupNorm(num_groups=min(groups, mff_ch), num_channels=mff_ch),
            nn.ReLU(inplace=True),
        )
        self.align_L3 = nn.Sequential(
            nn.Conv2d(1024, mff_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.GroupNorm(num_groups=min(groups, mff_ch), num_channels=mff_ch),
            nn.ReLU(inplace=True),
        )
        self.align_L4 = nn.Sequential(
            nn.Conv2d(2048, mff_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.GroupNorm(num_groups=min(groups, mff_ch), num_channels=mff_ch),
            nn.ReLU(inplace=True),
        )

    def _fuse(self, T):
        L2, L3, L4 = T["L2"], T["L3"], T["L4"]
        _, _, H4, W4 = L4.shape

        L2a = self.align_L2(F.adaptive_avg_pool2d(L2, output_size=(H4, W4)))
        L3a = self.align_L3(F.adaptive_avg_pool2d(L3, output_size=(H4, W4)))
        L4a = self.align_L4(L4)

        return torch.cat([L2a, L3a, L4a], dim=1)


class OCBE(_MFFBase):
    """MFF + deterministic OCE bottleneck. Returns phi."""

    def __init__(self, emb_dim=512, mff_ch=256, groups=32):
        super().__init__(mff_ch=mff_ch, groups=groups)
        self.oce = OCE(c_in=3 * mff_ch, emb_dim=emb_dim, groups=groups)

    def forward(self, T):
        fused = self._fuse(T)
        return self.oce(fused)


class LatentOCBE(_MFFBase):
    """MFF + VAE-style LatentOCE bottleneck. Returns (z, mu, logvar)."""

    def __init__(self, emb_dim=512, mff_ch=256, groups=32):
        super().__init__(mff_ch=mff_ch, groups=groups)
        self.oce = LatentOCE(c_in=3 * mff_ch, emb_dim=emb_dim, groups=groups)

    def forward(self, T):
        fused = self._fuse(T)
        return self.oce(fused)
