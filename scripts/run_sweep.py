"""
Autoresearch-compatible objective script.

Runs a single short-budget training experiment with given hyperparameters,
evaluates, and prints the target metric to stdout. Designed to be called by
autoresearch or similar hyperparameter search tools.

Supports both official (cosine) and custom (whitened MSE) architecture modes,
auto-detected from the config's bottleneck_type.

Usage:
    python scripts/run_sweep.py --config configs/mce_multi_class.yaml --training.epochs=50
    python scripts/run_sweep.py --config configs/mce_multi_class.yaml --loss.lambda_center=0.3 --loss.lambda_kl=0.05
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    import torch
    import numpy as np
    from torch.cuda.amp import GradScaler, autocast
    from scipy.ndimage import gaussian_filter
    from sklearn.metrics import roc_auc_score
    from tqdm import tqdm

    from rd4ad.models import build_rd4ad
    from rd4ad.losses import rd4ad_loss, cosine_loss, C_KL_Loss
    from rd4ad.data import build_loaders
    from rd4ad.evaluation import (
        compute_teacher_stats, anomaly_map_from_feats, cosine_anomaly_map,
    )
    from rd4ad.evaluation.metrics import get_mask_for_image, build_test_sample_meta
    from rd4ad.utils import load_config

    config = load_config()
    tc = config["training"]
    mc = config["model"]
    lc = config["loss"]
    dc = config["data"]
    ec = config.get("eval", {})

    experiment_name = config["experiment"]["name"] + "_sweep"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    bottleneck_type = mc.get("bottleneck_type", "official")
    is_latent = bottleneck_type in ("latent", "latent_official")
    is_official = bottleneck_type in ("official", "latent_official")
    img_size = tc.get("img_size", 256)

    # Build model
    model = build_rd4ad(config).to(device)

    # Determine loss type
    loss_type = tc.get("loss_type", "cosine" if is_official else "whitened_mse")

    # Build latent loss (only for latent bottleneck)
    c_kl_loss = None
    if is_latent:
        num_classes = lc.get("num_classes", len(dc["mvtec_roots"]))
        feat_dim = mc.get("emb_dim", 512)
        c_kl_loss = C_KL_Loss(
            num_classes=num_classes, feat_dim=feat_dim,
            lambda_center=lc.get("lambda_center", 0.5),
            lambda_kl=lc.get("lambda_kl", 0.01),
            lambda_inter=lc.get("lambda_inter", 1.0),
            margin=lc.get("margin", 1.0),
        ).to(device)

    # Optimizer — match train.py logic
    trainable = [p for p in model.parameters() if p.requires_grad]
    param_groups = [{"params": trainable, "weight_decay": tc.get("weight_decay", 0.0)}]
    if c_kl_loss is not None:
        param_groups.append({"params": c_kl_loss.parameters(), "weight_decay": 0.0})

    optimizer_type = tc.get("optimizer", "adam" if is_official else "adamw")
    adam_betas = tuple(tc.get("adam_betas", [0.5, 0.999] if is_official else [0.9, 0.999]))

    if optimizer_type == "adam":
        optimizer = torch.optim.Adam(param_groups, lr=tc["lr"], betas=adam_betas)
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=tc["lr"], betas=adam_betas)

    # Scheduler
    scheduler_type = tc.get("scheduler", "none" if is_official else "cosine")
    scheduler = None
    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=tc["epochs"], eta_min=1e-5
        )

    scaler = GradScaler(enabled=device.startswith("cuda"))

    # Data
    train_loader, stats_loader, test_loader = build_loaders(
        dc["mvtec_roots"], batch_train=tc["batch_size"],
        batch_stats=tc.get("batch_stats", tc["batch_size"]),
        batch_test=1, img_size=img_size,
        num_workers=tc.get("num_workers", 4),
    )

    # Teacher stats (needed for whitened_mse; computed for compat anyway)
    mu_stats, sd_stats = compute_teacher_stats(model.encoder, stats_loader, device)

    lambda_latent = lc.get("lambda_latent", 0.1)
    use_cosine = tc.get("use_cosine", True)
    cosine_weight = tc.get("cosine_weight", 0.5)

    # ---------- Train ----------
    for ep in range(tc["epochs"]):
        model.train()
        model.encoder.eval()

        for xb, labels in tqdm(train_loader, desc=f"ep {ep+1}/{tc['epochs']}", leave=False):
            xb = xb.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=device.startswith("cuda")):
                result = model(xb)
                teacher_feats = result["teacher_feats"]
                student_feats = result["student_feats"]

                # Reconstruction loss
                if loss_type == "cosine":
                    L_rd = cosine_loss(teacher_feats, student_feats)
                else:
                    L_rd = rd4ad_loss(teacher_feats, student_feats, mu_stats, sd_stats,
                                      use_cosine=use_cosine, cosine_weight=cosine_weight)

                # Latent loss
                if is_latent and c_kl_loss is not None:
                    mu = result["bottleneck_out"]["mu"].mean(dim=[2, 3])
                    logvar = result["bottleneck_out"]["logvar"].mean(dim=[2, 3])
                    L_lat, _ = c_kl_loss(mu, logvar, labels)
                    L_total = L_rd + lambda_latent * L_lat
                else:
                    L_total = L_rd

            if scaler.is_enabled():
                scaler.scale(L_total).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                L_total.backward()
                optimizer.step()

        if scheduler is not None:
            scheduler.step()

    # ---------- Evaluate ----------
    model.eval()
    class_roots = dc["mvtec_roots"]
    sample_meta = build_test_sample_meta(test_loader.dataset, class_roots)

    # Eval mode config
    anomaly_map_mode = ec.get("anomaly_map_mode", "cosine" if is_official else "whitened_mse")
    image_score_mode = ec.get("image_score_mode", "max" if is_official else "topk_zscore")
    gaussian_sigma = ec.get("gaussian_sigma", 4)

    all_scores_img, all_labels_img = [], []
    all_scores_px, all_labels_px = [], []

    with torch.no_grad():
        gi = 0
        for xb, _ in test_loader:
            xb = xb.to(device)
            result = model(xb)

            if anomaly_map_mode == "cosine":
                amap = cosine_anomaly_map(result["teacher_feats"], result["student_feats"], img_size)
            else:
                amap = anomaly_map_from_feats(result["teacher_feats"], result["student_feats"],
                                              mu_stats, sd_stats, img_size)

            for b in range(xb.size(0)):
                if gi >= len(sample_meta):
                    break
                img_path, mvtec_root, _ = sample_meta[gi]
                amap_b = amap[b, 0].cpu().numpy().astype(np.float32)
                amap_b = gaussian_filter(amap_b, sigma=gaussian_sigma)

                gt_b = get_mask_for_image(img_path, mvtec_root, img_size)
                label_img = int(gt_b.max().item() > 0)

                # Image-level score
                if image_score_mode == "max":
                    score_img = float(np.max(amap_b))
                else:
                    from rd4ad.evaluation import topk_zscore_score
                    score_img, _ = topk_zscore_score(torch.from_numpy(amap_b))

                all_scores_img.append(score_img)
                all_labels_img.append(label_img)

                # Pixel-level
                all_scores_px.append(amap_b.ravel())
                all_labels_px.append(gt_b.numpy().astype(int).ravel())

                gi += 1

    labels_img = np.array(all_labels_img)
    scores_img = np.array(all_scores_img)

    image_auroc = roc_auc_score(labels_img, scores_img) if len(np.unique(labels_img)) > 1 else 0.0

    pixel_auroc = 0.0
    if all_scores_px:
        px_s = np.concatenate(all_scores_px)
        px_l = np.concatenate(all_labels_px)
        if len(np.unique(px_l)) > 1:
            pixel_auroc = roc_auc_score(px_l, px_s)

    # Print metrics for autoresearch to parse
    print(f"\n{'='*50}")
    print(f"METRIC image_auroc={image_auroc:.6f}")
    print(f"METRIC pixel_auroc={pixel_auroc:.6f}")
    print(f"METRIC combined={(image_auroc + pixel_auroc) / 2:.6f}")
    print(f"{'='*50}")

    result_data = {
        "image_auroc": image_auroc,
        "pixel_auroc": pixel_auroc,
        "combined": (image_auroc + pixel_auroc) / 2,
        "config": {k: v for k, v in config.items() if k != "data"},  # exclude data paths
    }
    print(json.dumps(result_data))


if __name__ == "__main__":
    main()
