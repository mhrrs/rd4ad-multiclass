import torch.nn as nn
import torch.nn.functional as F

from .blocks import DecodeBlock


class Decoder(nn.Module):
    """
    Reverse/symmetric decoder. Maps bottleneck at L4 resolution back to L4, L3, L2 features.
    """

    def __init__(self, emb_dim=512, groups=32):
        super().__init__()
        self.c2, self.c3, self.c4 = 512, 1024, 2048

        self.dec4 = DecodeBlock(emb_dim, self.c4, upsample=False, groups=groups)
        self.dec3 = DecodeBlock(self.c4, self.c3, upsample=True, groups=groups)
        self.dec2 = DecodeBlock(self.c3, self.c2, upsample=True, groups=groups)

    def forward(self, phi, teacher_feats):
        size_L2 = teacher_feats["L2"].shape[-2:]
        size_L3 = teacher_feats["L3"].shape[-2:]
        size_L4 = teacher_feats["L4"].shape[-2:]

        f4 = self.dec4(phi)
        if f4.shape[-2:] != size_L4:
            f4 = F.interpolate(f4, size=size_L4, mode="bilinear", align_corners=False)

        f3 = self.dec3(f4)
        if f3.shape[-2:] != size_L3:
            f3 = F.interpolate(f3, size=size_L3, mode="bilinear", align_corners=False)

        f2 = self.dec2(f3)
        if f2.shape[-2:] != size_L2:
            f2 = F.interpolate(f2, size=size_L2, mode="bilinear", align_corners=False)

        return {"L4": f4, "L3": f3, "L2": f2}
