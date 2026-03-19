import torch


@torch.no_grad()
def compute_teacher_stats(teacher, stats_loader, device="cuda"):
    """
    Compute per-channel mean/std for each teacher feature map (L2, L3, L4).
    Returns: mu, sd dicts mapping layer name -> 1D tensor [C].
    """
    teacher.eval()
    sum_dict, sumsq_dict, count_dict = {}, {}, {}

    for xb, _ in stats_loader:
        xb = xb.to(device, non_blocking=True)
        feats = teacher(xb)

        for k, v in feats.items():
            B, C, H, W = v.shape
            v_flat = v.permute(1, 0, 2, 3).reshape(C, -1)

            if k not in sum_dict:
                sum_dict[k] = v_flat.sum(dim=1)
                sumsq_dict[k] = (v_flat ** 2).sum(dim=1)
                count_dict[k] = v_flat.shape[1]
            else:
                sum_dict[k] += v_flat.sum(dim=1)
                sumsq_dict[k] += (v_flat ** 2).sum(dim=1)
                count_dict[k] += v_flat.shape[1]

    mu, sd = {}, {}
    eps = 1e-6
    for k in sum_dict:
        cnt = count_dict[k]
        mu_k = sum_dict[k] / cnt
        var = torch.clamp(sumsq_dict[k] / cnt - mu_k ** 2, min=0.0)
        mu[k] = mu_k
        sd[k] = torch.sqrt(var + eps)

    return mu, sd
