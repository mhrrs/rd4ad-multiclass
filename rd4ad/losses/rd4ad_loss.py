import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_loss(teacher_feats, student_feats):
    """
    Official RD4AD loss: pure cosine similarity across all feature layers.

    For each layer, flattens features to (B, C*H*W) and computes
    mean(1 - cosine_similarity). Summed across layers.

    This is the ONLY loss used in the official implementation — no MSE,
    no feature whitening, no normalization.
    """
    cos = nn.CosineSimilarity()
    loss = 0
    layers = sorted(teacher_feats.keys())

    for name in layers:
        t = teacher_feats[name]
        s = student_feats[name]
        loss += torch.mean(1 - cos(
            t.view(t.shape[0], -1),
            s.view(s.shape[0], -1)
        ))

    return loss


def rd4ad_loss(teacher_feats, student_feats, mu, sd,
               use_cosine: bool = False, cosine_weight: float = 0.5):
    """
    Custom RD4AD loss with feature whitening (NOT used in official implementation).

    Computes per-layer whitened MSE (and optionally cosine similarity loss),
    then averages across layers. Requires precomputed teacher mu/sd statistics.
    """
    layers = sorted(teacher_feats.keys())
    loss_total = 0.0

    for name in layers:
        T = teacher_feats[name]
        S = student_feats[name]

        mu_k = mu[name].to(T.device)[None, :, None, None]
        sd_k = sd[name].to(T.device)[None, :, None, None]

        Tn = (T - mu_k) / sd_k
        Sn = (S - mu_k) / sd_k

        l2 = F.mse_loss(Sn, Tn)

        if not use_cosine:
            loss_total += l2
        else:
            B, C, H, W = Tn.shape
            T_flat = Tn.view(B, C, -1)
            S_flat = Sn.view(B, C, -1)
            cos = F.cosine_similarity(S_flat, T_flat, dim=1)
            cos_loss = 1.0 - cos.mean()
            loss_total += (1.0 - cosine_weight) * l2 + cosine_weight * cos_loss

    return loss_total / len(layers)
