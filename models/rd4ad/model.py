"""
Canonical-ish RD4AD implementation:
- Teacher: frozen ResNet-50 encoder (L2, L3, L4 features)
- OCBE: MFF (multi-scale feature fusion) + OCE bottleneck
- Student: decoder D with reverse / symmetric structure to E in spirit
           (decode blocks that map bottleneck -> L4, L3, L2)
- RD4AD module: wraps encoder, OCBE, decoder and returns
    teacher_feats, student_feats, phi
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models._utils import IntermediateLayerGetter

# ==================== Hyperparameters / widths ====================

WIDTH   = 1.0  # overall width multiplier for student / OCBE
MFF_CH  = int(256 * WIDTH)      # channels inside MFF alignment
EMB_DIM = int(256 * WIDTH * 2)  # bottleneck embedding dim (e.g., 512)
GN_GROUPS = 32                  # group norm groups in student + OCBE

# ----------------- reverse distillation 4 anomaly detection -----------------
class RD4AD(nn.Module):
    """
    Top-level RD4AD model:
        x -> Encoder (teacher)
          -> OCBE (MFF + OCE bottleneck)
          -> StudentDecoder (reverse symmetric decoder)

    forward(x) returns:
        teacher_feats: dict {"L2", "L3", "L4"}
        student_feats: dict {"L2", "L3", "L4"}
        phi:           bottleneck embedding (B, EMB_DIM, H4, W4)
    """
    def __init__(self, encoder, decoder, ocbe):
        super().__init__()
        self.encoder = encoder  # frozen teacher
        self.ocbe    = ocbe     # trainable
        self.decoder = decoder  # trainable

    def forward(self, x):
        # Teacher features
        teacher_feats = self.encoder(x)  # dict(L2,L3,L4)

        # Bottleneck embedding
        phi = self.ocbe(teacher_feats)   # B x EMB_DIM x H4 x W4

        # Student features (mirror scales)
        student_feats = self.decoder(phi, teacher_feats=teacher_feats)

        return teacher_feats, student_feats, phi


# ==================== Teacher Encoder ====================

class Encoder(nn.Module):
    """
    Frozen ResNet-50 backbone.
    Returns a dict of intermediate layer features:
        L2: "layer2" (Bx512xh2xw2)
        L3: "layer3" (Bx1024xh3xw3)
        L4: "layer4" (Bx2048xh4xw4)
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Identity()

        self.body = IntermediateLayerGetter(
            m, return_layers={"layer2": "L2", "layer3": "L3", "layer4": "L4"}
        )
        # freeze teacher
        for p in self.body.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x):
        return self.body(x)


# ==================== Utility blocks (student + OCBE) ====================

class ConvGNReLU(nn.Module):
    """
    Conv -> GroupNorm -> ReLU
    Reflection padding for k=3 to avoid border artifacts.
    """
    def __init__(self, c_in, c_out, k=3, s=1, p=1, groups=GN_GROUPS):
        super().__init__()
        self.pad = nn.ReflectionPad2d(p) if (k == 3 and p > 0) else nn.Identity()
        self.conv = nn.Conv2d(
            c_in, c_out, k, s,
            padding=0 if (k == 3 and p > 0) else p,
            bias=False,
        )
        self.gn  = nn.GroupNorm(num_groups=min(groups, c_out), num_channels=c_out)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.gn(self.conv(self.pad(x))))


class ResBlockGN(nn.Module):
    """
    Simple residual block with GroupNorm:
      1x1 -> 3x3 -> proj -> GN -> +skip -> ReLU
    """
    def __init__(self, c, bottleneck_ratio=2, groups=GN_GROUPS):
        super().__init__()
        mid = max(8, c // bottleneck_ratio)
        self.conv1 = ConvGNReLU(c,   mid, k=1, s=1, p=0, groups=groups)
        self.conv2 = ConvGNReLU(mid, mid, k=3, s=1, p=1, groups=groups)
        self.proj  = nn.Conv2d(mid, c, 1, 1, 0, bias=False)
        self.gn3   = nn.GroupNorm(num_groups=min(groups, c), num_channels=c)
        self.act   = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        out = self.gn3(self.proj(out))
        return self.act(out + x)


class DecodeBlock(nn.Module):
    """
    One "reverse" block:
      - optional upsampling via ConvTranspose2d (stride=2)
      - two ConvGNReLU convs
      - residual skip connection (identity or 1x1 conv)
    """
    def __init__(self, in_ch, out_ch, upsample: bool, groups=GN_GROUPS):
        super().__init__()
        self.upsample = None
        if upsample:
            # mirror of encoder downsampling (stride=2 conv)
            self.upsample = nn.ConvTranspose2d(
                in_ch, out_ch, kernel_size=2, stride=2, bias=False
            )
            in_for_main = out_ch
        else:
            self.upsample = None
            in_for_main = in_ch

        self.conv1 = ConvGNReLU(in_for_main, out_ch, k=3, s=1, p=1, groups=groups)
        self.conv2 = ConvGNReLU(out_ch, out_ch, k=3, s=1, p=1, groups=groups)

        # skip path
        if upsample:
            # after ConvTranspose2d, we already have out_ch channels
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


# ==================== OCBE: MFF + OCE ====================

class OCBE(nn.Module):
    """
    One-Class Bottleneck Embedding: MFF + OCE

    MFF:
      - Aligns multi-scale teacher features (L2,L3,L4) to L4 resolution
      - Uses 1x1 + 3x3 convs to make them have MFF_CH channels
      - Concatenates them along the channel dimension

    OCE:
      - Condenses concatenated feature into EMB_DIM channels
      - A small ConvGNReLU + ResBlockGN + 1x1 conv stack
    """
    def __init__(self, emb_dim=EMB_DIM, mff_ch=MFF_CH, groups=GN_GROUPS):
        super().__init__()
        # teacher channels for ResNet-50: L2=512, L3=1024, L4=2048
        self.align_L2 = nn.Sequential(
            # bring to L4 resolution via adaptive pooling, then 1x1 conv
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

        fused_ch = 3 * mff_ch
        self.oce = OCE(c_in=fused_ch, emb_dim=emb_dim, groups=groups)

    def forward(self, T):
        """
        T: dict with keys "L2","L3","L4"
        Returns: phi (B, EMB_DIM, H4, W4)
        """
        L2, L3, L4 = T["L2"], T["L3"], T["L4"]
        B, C4, H4, W4 = L4.shape

        # Align spatial sizes to L4 by adaptive pooling (simpler & robust)
        L2a = F.adaptive_avg_pool2d(L2, output_size=(H4, W4))
        L3a = F.adaptive_avg_pool2d(L3, output_size=(H4, W4))
        L4a = L4

        # Align channels
        L2a = self.align_L2(L2a)
        L3a = self.align_L3(L3a)
        L4a = self.align_L4(L4a)

        # Concatenate multi-scale features
        fused = torch.cat([L2a, L3a, L4a], dim=1)  # B x (3*mff_ch) x H4 x W4

        # One-class embedding
        phi = self.oce(fused)  # B x EMB_DIM x H4 x W4
        return phi


class OCE(nn.Module):
    """
    One-Class Embedding block:
      ConvGNReLU -> ResBlockGN -> 1x1 conv
    Note: we do NOT normalize phi here; cosine similarity is applied
    on teacher/student features later, not on phi directly.
    """
    def __init__(self, c_in: int, emb_dim: int = 256, groups: int = GN_GROUPS):
        super().__init__()
        self.net = nn.Sequential(
            ConvGNReLU(c_in, emb_dim, 3, 1, 1, groups=groups),
            ResBlockGN(emb_dim, groups=groups),
            nn.Conv2d(emb_dim, emb_dim, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, fused_feats):
        return self.net(fused_feats)  # (B, emb_dim, H, W)


# ==================== Student Decoder (reverse ResNet-ish) ====================

class Decoder(nn.Module):
    """
    Reverse / symmetric decoder D.

    Given bottleneck phi at L4 resolution (B, EMB_DIM, H4, W4):
      - D^4: maps phi -> f_D^4 (C4=2048, H4, W4)
      - D^3: upsample -> f_D^3 (C3=1024, H3, W3)
      - D^2: upsample -> f_D^2 (C2=512,  H2, W2)

    We then interpolate each f_D^k to exactly match teacher feature sizes.
    """
    def __init__(self, emb_dim=EMB_DIM, groups=GN_GROUPS):
        super().__init__()
        # ResNet-50 encoder channels
        self.c2 = 512
        self.c3 = 1024
        self.c4 = 2048

        # D^4: bottleneck -> L4
        self.dec4 = DecodeBlock(emb_dim, self.c4, upsample=False, groups=groups)

        # D^3: L4 -> L3 (upsample x2)
        self.dec3 = DecodeBlock(self.c4, self.c3, upsample=True, groups=groups)

        # D^2: L3 -> L2 (upsample x2)
        self.dec2 = DecodeBlock(self.c3, self.c2, upsample=True, groups=groups)

    def forward(self, phi, teacher_feats):
        """
        phi: (B, EMB_DIM, H4, W4) bottleneck from OCBE
        teacher_feats: dict with "L2","L3","L4" (for spatial alignment)

        Returns:
            dict {"L2", "L3", "L4"} with same spatial sizes as teacher.
        """
        # teacher spatial sizes
        size_L2 = teacher_feats["L2"].shape[-2:]
        size_L3 = teacher_feats["L3"].shape[-2:]
        size_L4 = teacher_feats["L4"].shape[-2:]

        f4 = self.dec4(phi)  # B x c4 x ~H4 x ~W4
        if f4.shape[-2:] != size_L4:
            f4 = F.interpolate(f4, size=size_L4, mode="bilinear", align_corners=False)

        f3 = self.dec3(f4)   # B x c3 x ~H3 x ~W3
        if f3.shape[-2:] != size_L3:
            f3 = F.interpolate(f3, size=size_L3, mode="bilinear", align_corners=False)

        f2 = self.dec2(f3)   # B x c2 x ~H2 x ~W2
        if f2.shape[-2:] != size_L2:
            f2 = F.interpolate(f2, size=size_L2, mode="bilinear", align_corners=False)

        return {"L4": f4, "L3": f3, "L2": f2}
