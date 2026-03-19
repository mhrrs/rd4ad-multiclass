"""
Unified training script for all RD4AD variants.

Usage:
    python scripts/train.py --config configs/rd4ad_official.yaml
    python scripts/train.py --config configs/mce_multi_class.yaml
    python scripts/train.py --config configs/rd4ad_official.yaml --training.lr=0.01
"""

import os
import sys
import json
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rd4ad.models import build_rd4ad
from rd4ad.losses import rd4ad_loss, cosine_loss, C_KL_Loss
from rd4ad.data import build_loaders
from rd4ad.evaluation import compute_teacher_stats, compute_global_amap_stats
from rd4ad.utils import load_config, save_checkpoint


def main():
    config = load_config()
    tc = config["training"]
    mc = config["model"]
    lc = config["loss"]
    dc = config["data"]
    oc = config.get("output", {})

    experiment_name = config["experiment"]["name"]
    save_dir = oc.get("save_dir", f"results/{experiment_name}").replace(
        "${experiment.name}", experiment_name
    )
    os.makedirs(save_dir, exist_ok=True)

    # Save config for reproducibility
    with open(Path(save_dir) / "config.yaml", "w") as f:
        import yaml
        yaml.dump(config, f, default_flow_style=False)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Experiment: {experiment_name}")

    # Build model
    model = build_rd4ad(config).to(device)
    bottleneck_type = mc.get("bottleneck_type", "official")
    is_latent = bottleneck_type in ("latent", "latent_official")
    is_official = bottleneck_type in ("official", "latent_official")

    # Determine loss type from config
    loss_type = tc.get("loss_type", "cosine" if is_official else "whitened_mse")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"# trainable params: {sum(p.numel() for p in trainable_params):,}")
    print(f"Bottleneck: {bottleneck_type} | Loss: {loss_type}")

    # Build latent loss (only for latent bottleneck)
    c_kl_loss = None
    if is_latent:
        num_classes = lc.get("num_classes", len(dc["mvtec_roots"]))
        feat_dim = mc.get("emb_dim", 512)
        c_kl_loss = C_KL_Loss(
            num_classes=num_classes,
            feat_dim=feat_dim,
            lambda_center=lc.get("lambda_center", 0.5),
            lambda_kl=lc.get("lambda_kl", 0.01),
            lambda_inter=lc.get("lambda_inter", 1.0),
            margin=lc.get("margin", 1.0),
        ).to(device)

    # Optimizer
    param_groups = [{"params": trainable_params, "weight_decay": tc.get("weight_decay", 0.0)}]
    if c_kl_loss is not None:
        param_groups.append({"params": c_kl_loss.parameters(), "weight_decay": 0.0})

    optimizer_type = tc.get("optimizer", "adam" if is_official else "adamw")
    adam_betas = tuple(tc.get("adam_betas", [0.5, 0.999] if is_official else [0.9, 0.999]))

    if optimizer_type == "adam":
        optimizer = torch.optim.Adam(param_groups, lr=tc["lr"], betas=adam_betas)
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=tc["lr"], betas=adam_betas)

    print(f"Optimizer: {optimizer_type}(lr={tc['lr']}, betas={adam_betas})")

    # Scheduler
    scheduler_type = tc.get("scheduler", "none" if is_official else "cosine")
    scheduler = None
    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=tc["epochs"], eta_min=1e-5
        )
        print(f"Scheduler: CosineAnnealing")
    else:
        print(f"Scheduler: none")

    scaler = GradScaler(enabled=device.startswith("cuda"))

    # Data
    train_loader, stats_loader, test_loader = build_loaders(
        dc["mvtec_roots"],
        batch_train=tc["batch_size"],
        batch_stats=tc.get("batch_stats", tc["batch_size"]),
        batch_test=tc.get("batch_test", 1),
        img_size=tc.get("img_size", 256),
        num_workers=tc.get("num_workers", 4),
    )

    # Teacher stats (only needed for whitened_mse loss and custom anomaly maps)
    mu_stats, sd_stats = None, None
    if loss_type == "whitened_mse":
        mu_stats, sd_stats = compute_teacher_stats(model.encoder.to(device), stats_loader, device)
        print("Computed teacher stats (needed for whitened MSE loss).")
    else:
        # Still compute for checkpoint saving (eval may need them for custom variants)
        # For official mode, compute lightweight stats for anomaly map compatibility
        mu_stats, sd_stats = compute_teacher_stats(model.encoder.to(device), stats_loader, device)
        print("Computed teacher stats (for checkpoint compatibility).")

    # Training loop
    lambda_latent = lc.get("lambda_latent", 0.1)
    use_cosine = tc.get("use_cosine", True)
    cosine_weight = tc.get("cosine_weight", 0.5)
    train_log = []

    for ep in range(tc["epochs"]):
        model.train()
        model.encoder.eval()

        running_total, running_rd, running_latent = 0.0, 0.0, 0.0
        running_components = {"kl_loss": 0.0, "center_loss": 0.0, "inter_class_loss": 0.0}
        num_batches = 0

        for xb, labels in tqdm(train_loader, desc=f"epoch {ep+1}/{tc['epochs']}"):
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

                # Latent loss (only for latent bottleneck)
                L_latent_val = 0.0
                components = {}
                if is_latent and c_kl_loss is not None:
                    mu = result["bottleneck_out"]["mu"]
                    logvar = result["bottleneck_out"]["logvar"]
                    mu_pooled = mu.mean(dim=[2, 3])
                    logvar_pooled = logvar.mean(dim=[2, 3])
                    L_latent, components = c_kl_loss(mu_pooled, logvar_pooled, labels)
                    L_latent_val = L_latent
                    L_total = L_rd + lambda_latent * L_latent
                else:
                    L_total = L_rd

            if scaler.is_enabled():
                scaler.scale(L_total).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                L_total.backward()
                optimizer.step()

            running_total += L_total.item()
            running_rd += L_rd.item()
            if isinstance(L_latent_val, torch.Tensor):
                running_latent += L_latent_val.item()
            for k, v in components.items():
                running_components[k] += v
            num_batches += 1

        if scheduler is not None:
            scheduler.step()

        n = max(num_batches, 1)
        epoch_log = {
            "epoch": ep + 1,
            "total_loss": running_total / n,
            "rd4ad_loss": running_rd / n,
            "latent_loss": running_latent / n,
            "lr": scheduler.get_last_lr()[0] if scheduler else tc["lr"],
        }
        for k in running_components:
            epoch_log[k] = running_components[k] / n
        train_log.append(epoch_log)

        print(f"[{ep+1:03d}/{tc['epochs']}] "
              f"loss={epoch_log['total_loss']:.4f} "
              f"rd={epoch_log['rd4ad_loss']:.4f} "
              f"lat={epoch_log['latent_loss']:.4f} "
              f"lr={epoch_log['lr']:.2e}")

        # Periodic eval during training (official does this every 10 epochs)
        if tc.get("eval_every") and (ep + 1) % tc["eval_every"] == 0:
            from rd4ad.evaluation import cosine_anomaly_map
            from sklearn.metrics import roc_auc_score
            from scipy.ndimage import gaussian_filter
            import numpy as np

            model.eval()
            gt_list_sp, pr_list_sp = [], []
            with torch.no_grad():
                for img_batch, gt_batch, label_batch, *_ in test_loader:
                    img_batch = img_batch.to(device)
                    res = model(img_batch)
                    amap = cosine_anomaly_map(res["teacher_feats"], res["student_feats"],
                                              img_batch.shape[-1])
                    amap_np = amap[0, 0].cpu().numpy()
                    amap_np = gaussian_filter(amap_np, sigma=4)
                    gt_list_sp.append(int(label_batch.item() != 0) if hasattr(label_batch, 'item')
                                      else int(label_batch[0].item() != 0))
                    pr_list_sp.append(np.max(amap_np))

            if len(set(gt_list_sp)) > 1:
                auroc_sp = roc_auc_score(gt_list_sp, pr_list_sp)
                print(f"  [eval] Image AUROC: {auroc_sp:.3f}")

        # Checkpoint
        if (ep + 1) % tc.get("checkpoint_every", 10) == 0:
            amap_stats = compute_global_amap_stats(
                model, stats_loader, mu_stats, sd_stats, device,
                img_size=tc.get("img_size", 256)
            )
            save_checkpoint(
                Path(save_dir) / f"{experiment_name}_ep{ep+1}.pt",
                model, mu_stats, sd_stats, config,
                epoch=ep + 1, optimizer=optimizer, scheduler=scheduler,
                c_kl_loss=c_kl_loss, amap_stats=amap_stats,
                train_log=train_log,
            )

    # Final save
    amap_stats = compute_global_amap_stats(
        model, stats_loader, mu_stats, sd_stats, device,
        img_size=tc.get("img_size", 256)
    )
    save_checkpoint(
        Path(save_dir) / f"{experiment_name}_final.pt",
        model, mu_stats, sd_stats, config,
        epoch=tc["epochs"], optimizer=optimizer, scheduler=scheduler,
        c_kl_loss=c_kl_loss, amap_stats=amap_stats,
        train_log=train_log,
    )

    # Save training log as JSON for plotting
    with open(Path(save_dir) / "train_log.json", "w") as f:
        json.dump(train_log, f, indent=2)

    print(f"Training complete. Results in: {save_dir}")


if __name__ == "__main__":
    main()
