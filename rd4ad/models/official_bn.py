"""
Official RD4AD BN_layer (bottleneck network).

Multi-scale feature fusion using spatial alignment convolutions, concatenation,
and a ResNet bottleneck block. Uses BatchNorm (not GroupNorm).

Ported from: github.com/hq-deng/RD4AD — resnet.py BN_layer class.
"""

import torch
import torch.nn as nn
from typing import Type, Optional, Callable


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    """Standard ResNet bottleneck block for the BN_layer."""
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None,
                 groups=1, base_width=64, dilation=1, norm_layer=None):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class BNLayer(nn.Module):
    """
    Official RD4AD bottleneck: fuses multi-scale encoder features via spatial
    alignment convolutions, concatenation, and a ResNet bottleneck block.

    Takes encoder features {L1: 256ch, L2: 512ch, L3: 1024ch} and produces
    a 2048ch feature map at half L3's spatial resolution.

    Architecture:
      L1 (256ch) → conv3x3(s2) → BN → ReLU → conv3x3(s2) → BN → ReLU → 1024ch
      L2 (512ch) → conv3x3(s2) → BN → ReLU → 1024ch
      L3 (1024ch) → pass-through → 1024ch
      Concatenate → 3072ch → ResNet bottleneck layer (3 blocks) → 2048ch
    """

    def __init__(self, block=Bottleneck, layers=3, groups=1,
                 width_per_group=64, norm_layer=None):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        self.groups = groups
        self.base_width = width_per_group

        exp = block.expansion  # 4

        self.inplanes = 256 * exp  # 1024
        self.dilation = 1

        # Main fusion block: 3*1024 = 3072 → 2048
        self.bn_layer = self._make_layer(block, 512, layers, stride=2)

        # Spatial alignment convolutions
        # L1 (256ch) → downsample 4x spatially to match L3
        self.conv1 = conv3x3(64 * exp, 128 * exp, 2)   # 256→512, stride 2
        self.bn1 = norm_layer(128 * exp)
        self.conv2 = conv3x3(128 * exp, 256 * exp, 2)  # 512→1024, stride 2
        self.bn2 = norm_layer(256 * exp)

        # L2 (512ch) → downsample 2x spatially to match L3
        self.conv3 = conv3x3(128 * exp, 256 * exp, 2)  # 512→1024, stride 2
        self.bn3 = norm_layer(256 * exp)

        self.relu = nn.ReLU(inplace=True)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation

        # First block downsamples from 3*inplanes to planes*expansion
        if stride != 1 or self.inplanes * 3 != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes * 3, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes * 3, planes, stride, downsample,
                            self.groups, self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def forward(self, features):
        """
        Args:
            features: dict with keys L1 (256ch), L2 (512ch), L3 (1024ch)
        Returns:
            2048ch feature tensor
        """
        l1 = features["L1"]
        l2 = features["L2"]
        l3 = features["L3"]

        # Align L1: 256ch → 512ch(stride2) → 1024ch(stride2) — matches L3 spatial
        l1_aligned = self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(l1))))))

        # Align L2: 512ch → 1024ch(stride2) — matches L3 spatial
        l2_aligned = self.relu(self.bn3(self.conv3(l2)))

        # Concatenate: 1024 + 1024 + 1024 = 3072ch
        fused = torch.cat([l1_aligned, l2_aligned, l3], dim=1)

        # Pass through ResNet bottleneck: 3072 → 2048
        return self.bn_layer(fused)


class LatentBNLayer(nn.Module):
    """
    VAE-style extension of the official BNLayer for multi-class latent separation.

    Wraps BNLayer and adds mu/logvar heads + reparameterization on the 2048ch output.
    This allows the multi-class center loss / KL separation to operate in the
    official architecture's latent space.

    forward() returns (z, mu, logvar) — same interface as LatentOCBE.
    """

    def __init__(self, emb_dim=2048, width_per_group=128, norm_layer=None):
        super().__init__()
        self.bn_layer = BNLayer(width_per_group=width_per_group, norm_layer=norm_layer)

        # mu/logvar heads on top of BNLayer's 2048ch output
        self.mu_head = conv1x1(2048, emb_dim)
        self.logvar_head = conv1x1(2048, emb_dim)

        # Initialize logvar head near zero so std ≈ 1 at start of training.
        # Random init can produce extreme logvar → exp() overflow → NaN.
        nn.init.zeros_(self.logvar_head.weight)

    def forward(self, features):
        """
        Args:
            features: dict with keys L1, L2, L3 from encoder
        Returns:
            (z, mu, logvar) tensors, each of shape (B, emb_dim, H, W)
        """
        h = self.bn_layer(features)

        mu = self.mu_head(h)
        logvar = self.logvar_head(h)

        # Clamp logvar to prevent numerical instability
        logvar = torch.clamp(logvar, min=-10.0, max=2.0)

        # Reparameterization trick
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + std * eps

        return z, mu, logvar
