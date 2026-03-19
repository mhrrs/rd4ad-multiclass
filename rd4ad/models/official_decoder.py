"""
Official RD4AD reverse ResNet decoder with transposed convolutions.

The decoder mirrors the encoder but upsamples instead of downsampling,
using ConvTranspose2d (deconv2x2) where the encoder uses strided convolutions.

Ported from: github.com/hq-deng/RD4AD — de_resnet.py
"""

import torch
import torch.nn as nn


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


def deconv2x2(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """2x2 transposed convolution for upsampling (replaces strided conv)."""
    return nn.ConvTranspose2d(in_planes, out_planes, kernel_size=2, stride=stride,
                              groups=groups, bias=False, dilation=dilation)


class DecoderBottleneck(nn.Module):
    """
    Reverse ResNet bottleneck: uses ConvTranspose2d for stride-2 layers
    instead of strided Conv2d, producing spatial upsampling.
    """
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, upsample=None,
                 groups=1, base_width=64, dilation=1, norm_layer=None):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups

        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        # Use transposed conv for upsampling when stride == 2
        if stride == 2:
            self.conv2 = deconv2x2(width, width, stride, groups, dilation)
        else:
            self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.upsample = upsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.upsample is not None:
            identity = self.upsample(x)
        out += identity
        return self.relu(out)


class OfficialDecoder(nn.Module):
    """
    Official RD4AD reverse ResNet decoder.

    Takes 2048ch bottleneck output and progressively upsamples:
      layer1: 2048 → 1024ch (upsample 2x)  — matches encoder L3
      layer2: 1024 → 512ch  (upsample 2x)  — matches encoder L2
      layer3: 512  → 256ch  (upsample 2x)  — matches encoder L1

    Returns dict {L1: 256ch, L2: 512ch, L3: 1024ch} to match encoder feature keys.
    """

    def __init__(self, block=DecoderBottleneck, layers=(3, 4, 6, 3),
                 groups=1, width_per_group=64, norm_layer=None):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        self.groups = groups
        self.base_width = width_per_group

        self.inplanes = 512 * block.expansion  # 2048
        self.dilation = 1

        # Progressive upsampling layers
        self.layer1 = self._make_layer(block, 256, layers[0], stride=2)  # 2048→1024
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)  # 1024→512
        self.layer3 = self._make_layer(block, 64, layers[2], stride=2)   # 512→256

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        norm_layer = self._norm_layer
        upsample = None

        if stride != 1 or self.inplanes != planes * block.expansion:
            upsample = nn.Sequential(
                deconv2x2(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, upsample,
                            self.groups, self.base_width, 1, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def forward(self, x, teacher_feats=None):
        """
        Args:
            x: 2048ch bottleneck output from BNLayer
            teacher_feats: ignored (present for API compatibility with custom decoder)
        Returns:
            dict with L1 (256ch), L2 (512ch), L3 (1024ch) matching encoder keys
        """
        feat_L3 = self.layer1(x)   # 2048→1024, upsample 2x
        feat_L2 = self.layer2(feat_L3)  # 1024→512, upsample 2x
        feat_L1 = self.layer3(feat_L2)  # 512→256, upsample 2x

        return {"L1": feat_L1, "L2": feat_L2, "L3": feat_L3}
