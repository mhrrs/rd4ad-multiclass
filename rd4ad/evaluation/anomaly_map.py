import torch
import torch.nn.functional as F


def cosine_anomaly_map(teacher_feats, student_feats, img_size=256):
    """
    Official RD4AD anomaly map: 1 - cosine_similarity per spatial location,
    upsampled to img_size, summed across layers.

    This is what the official implementation uses for both pixel AUROC
    and image scoring (np.max of this map = image anomaly score).
    """
    layers = sorted(teacher_feats.keys())
    device = teacher_feats[layers[0]].device
    B = teacher_feats[layers[0]].shape[0]

    anomaly_map = torch.zeros(B, 1, img_size, img_size, device=device)

    for name in layers:
        t = teacher_feats[name]
        s = student_feats[name]

        # Per-pixel cosine similarity: [B, H, W]
        a_map = 1 - F.cosine_similarity(s, t, dim=1)
        a_map = a_map.unsqueeze(1)  # [B, 1, H, W]
        a_map = F.interpolate(a_map, size=img_size, mode='bilinear', align_corners=True)
        anomaly_map += a_map

    return anomaly_map


def anomaly_map_from_feats(teacher_feats, student_feats, mu_stats, sd_stats, img_size=256):
    """
    Custom anomaly map: whitened MSE difference across layers.
    Requires precomputed teacher mu/sd statistics.
    NOT used in official RD4AD — kept for custom/latent variants.
    """
    layers = sorted(teacher_feats.keys())
    amap_list = []

    for name in layers:
        T = teacher_feats[name]
        S = student_feats[name]

        mu_k = mu_stats[name].to(T.device)[None, :, None, None]
        sd_k = sd_stats[name].to(T.device)[None, :, None, None].clamp_min(1e-6)

        Tn = (T - mu_k) / sd_k
        Sn = (S - mu_k) / sd_k

        diff = (Sn - Tn) ** 2
        score = diff.mean(dim=1, keepdim=True)

        score_up = F.interpolate(
            score, size=(img_size, img_size), mode="bilinear", align_corners=False
        )
        amap_list.append(score_up)

    return torch.stack(amap_list, dim=0).mean(dim=0)


@torch.no_grad()
def compute_global_amap_stats(model, loader, mu_stats, sd_stats, device,
                              img_size=256, max_samples=2_000_000, per_image_samples=2048):
    """Approximate dataset-level anomaly map statistics by sampling pixels."""
    model.eval()
    samples = []
    total = 0

    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)

        result = model(xb)
        teacher_feats = result["teacher_feats"]
        student_feats = result["student_feats"]

        amap = anomaly_map_from_feats(teacher_feats, student_feats, mu_stats, sd_stats, img_size)
        amap = amap[:, 0]  # [B,H,W]

        B, H, W = amap.shape
        flat = amap.reshape(B, -1)

        k = min(per_image_samples, flat.shape[1])
        idx = torch.randint(0, flat.shape[1], (B, k), device=flat.device)
        picked = flat.gather(1, idx).reshape(-1).detach().cpu()

        samples.append(picked)
        total += picked.numel()
        if total >= max_samples:
            break

    vals = torch.cat(samples)
    if vals.numel() > max_samples:
        vals = vals[:max_samples]

    return {
        "max": vals.max().item(),
        "p99": torch.quantile(vals, 0.99).item(),
        "p995": torch.quantile(vals, 0.995).item(),
    }
