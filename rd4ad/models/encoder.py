import torch
import torch.nn as nn
from torchvision.models import (
    resnet50, ResNet50_Weights,
    wide_resnet50_2, Wide_ResNet50_2_Weights,
)
from torchvision.models._utils import IntermediateLayerGetter


class Encoder(nn.Module):
    """
    Frozen backbone encoder.

    Architectures:
      - "wide_resnet50_2" (official RD4AD): returns L1 (256ch), L2 (512ch), L3 (1024ch)
      - "resnet50" (custom variant): returns L2 (512ch), L3 (1024ch), L4 (2048ch)

    The official RD4AD paper uses wide_resnet50_2 with IMAGENET1K_V1 weights.
    """

    CONFIGS = {
        "wide_resnet50_2": {
            "factory": wide_resnet50_2,
            "weights": Wide_ResNet50_2_Weights.IMAGENET1K_V1,
            "return_layers": {"layer1": "L1", "layer2": "L2", "layer3": "L3"},
        },
        "resnet50": {
            "factory": resnet50,
            "weights": ResNet50_Weights.IMAGENET1K_V2,
            "return_layers": {"layer2": "L2", "layer3": "L3", "layer4": "L4"},
        },
    }

    def __init__(self, pretrained: bool = True, arch: str = "wide_resnet50_2"):
        super().__init__()
        if arch not in self.CONFIGS:
            raise ValueError(f"Unknown encoder arch: {arch}. Choose from {list(self.CONFIGS.keys())}")

        cfg = self.CONFIGS[arch]
        m = cfg["factory"](weights=cfg["weights"] if pretrained else None)
        m.fc = nn.Identity()

        self.body = IntermediateLayerGetter(m, return_layers=cfg["return_layers"])
        for p in self.body.parameters():
            p.requires_grad = False

        self.arch = arch

    @torch.no_grad()
    def forward(self, x):
        return self.body(x)
