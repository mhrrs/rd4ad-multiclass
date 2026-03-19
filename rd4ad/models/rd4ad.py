import torch.nn as nn

from .encoder import Encoder
from .decoder import Decoder
from .bottleneck import OCBE, LatentOCBE
from .official_bn import BNLayer, LatentBNLayer
from .official_decoder import OfficialDecoder


class RD4AD(nn.Module):
    """
    Top-level RD4AD model. Works with all bottleneck variants:
      - "official": BNLayer bottleneck + reverse ResNet decoder (matches the paper)
      - "latent_official": LatentBNLayer (VAE on official arch) + reverse ResNet decoder
      - "oce": custom OCBE bottleneck + custom GroupNorm decoder
      - "latent": custom LatentOCBE (VAE) bottleneck + custom GroupNorm decoder

    forward(x) returns a dict:
        teacher_feats: dict of encoder features
        student_feats: dict of decoder features (same keys as teacher)
        bottleneck_out: {"phi"} for official/oce, or {"z", "mu", "logvar"} for latent
    """

    def __init__(self, encoder, decoder, ocbe):
        super().__init__()
        self.encoder = encoder
        self.ocbe = ocbe
        self.decoder = decoder
        self._is_latent = isinstance(ocbe, (LatentOCBE, LatentBNLayer))

    def forward(self, x):
        teacher_feats = self.encoder(x)

        if self._is_latent:
            z, mu, logvar = self.ocbe(teacher_feats)
            student_feats = self.decoder(z, teacher_feats)
            bottleneck_out = {"z": z, "mu": mu, "logvar": logvar}
        else:
            phi = self.ocbe(teacher_feats)
            student_feats = self.decoder(phi, teacher_feats)
            bottleneck_out = {"phi": phi}

        return {
            "teacher_feats": teacher_feats,
            "student_feats": student_feats,
            "bottleneck_out": bottleneck_out,
        }


def build_rd4ad(config: dict) -> RD4AD:
    """Factory function: build an RD4AD model from a config dict."""
    mc = config["model"]
    bottleneck_type = mc.get("bottleneck_type", "official")

    if bottleneck_type in ("official", "latent_official"):
        # Official architecture: wide_resnet50_2 encoder + reverse ResNet decoder
        arch = mc.get("encoder_arch", "wide_resnet50_2")
        encoder = Encoder(pretrained=True, arch=arch)

        width_per_group = 128 if "wide" in arch else 64

        if bottleneck_type == "latent_official":
            emb_dim = mc.get("emb_dim", 2048)
            ocbe = LatentBNLayer(emb_dim=emb_dim, width_per_group=width_per_group)
        else:
            ocbe = BNLayer(width_per_group=width_per_group)

        decoder = OfficialDecoder(width_per_group=width_per_group)

        return RD4AD(encoder, decoder, ocbe)

    # Custom variants use resnet50 encoder + custom decoder
    emb_dim = mc.get("emb_dim", 512)
    mff_ch = mc.get("mff_ch", 256)
    groups = mc.get("gn_groups", 32)
    arch = mc.get("encoder_arch", "resnet50")

    encoder = Encoder(pretrained=True, arch=arch)

    if bottleneck_type == "oce":
        ocbe = OCBE(emb_dim=emb_dim, mff_ch=mff_ch, groups=groups)
    else:
        ocbe = LatentOCBE(emb_dim=emb_dim, mff_ch=mff_ch, groups=groups)

    decoder = Decoder(emb_dim=emb_dim, groups=groups)

    return RD4AD(encoder, decoder, ocbe)
