"""
Record structured evaluation results from a trained checkpoint.

Runs full evaluation (AUROC, PRO-AUC, classification) and saves results
as a JSON file alongside the checkpoint for comparison across experiments.

Usage:
    python scripts/record_results.py --config configs/mce_multi_class.yaml --checkpoint results/mce_multi_3class/mce_multi_3class_final.pt
"""

import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rd4ad.models import build_rd4ad
from rd4ad.losses import C_KL_Loss
from rd4ad.data import build_loaders
from rd4ad.evaluation import (
    anomaly_map_from_feats, cosine_anomaly_map, topk_zscore_score, compute_pro,
    compute_teacher_stats,
)
from rd4ad.evaluation.metrics import get_mask_for_image, build_test_sample_meta
from rd4ad.evaluation.classifier import LatentClassifier
from rd4ad.utils import load_config, load_checkpoint


def main():
    config = load_config()

    # Get checkpoint path from CLI
    ckpt_path = None
    for i, arg in enumerate(sys.argv):
        if arg == "--checkpoint" and i + 1 < len(sys.argv):
            ckpt_path = sys.argv[i + 1]
    if ckpt_path is None:
        raise ValueError("Specify --checkpoint path/to/checkpoint.pt")

    tc = config["training"]
    mc = config["model"]
    lc = config["loss"]
    dc = config["data"]
    ec = config.get("eval", {})
    oc = config.get("output", {})

    experiment_name = config["experiment"]["name"]
    save_dir = oc.get("save_dir", f"results/{experiment_name}").replace(
        "${experiment.name}", experiment_name
    )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    bottleneck_type = mc.get("bottleneck_type", "official")
    is_latent = bottleneck_type in ("latent", "latent_official")
    is_official = bottleneck_type in ("official", "latent_official")
    img_size = tc.get("img_size", 256)
    class_roots = dc["mvtec_roots"]
    class_names = [Path(r).name for r in class_roots]
    num_envs = len(class_roots)

    # Eval mode
    anomaly_map_mode = ec.get("anomaly_map_mode", "cosine" if is_official else "whitened_mse")
    image_score_mode = ec.get("image_score_mode", "max" if is_official else "topk_zscore")
    gaussian_sigma = ec.get("gaussian_sigma", 4)

    # Build model and load checkpoint
    model = build_rd4ad(config).to(device)

    c_kl_loss = None
    if is_latent:
        num_classes = lc.get("num_classes", num_envs)
        c_kl_loss = C_KL_Loss(
            num_classes=num_classes, feat_dim=mc.get("emb_dim", 512),
            lambda_center=lc.get("lambda_center", 0.5),
            lambda_kl=lc.get("lambda_kl", 0.01),
            lambda_inter=lc.get("lambda_inter", 1.0),
            margin=lc.get("margin", 1.0),
        ).to(device)

    ckpt_data = load_checkpoint(ckpt_path, model, device, c_kl_loss=c_kl_loss)
    mu_stats = ckpt_data["mu_stats"]
    sd_stats = ckpt_data["sd_stats"]
    model.eval()

    # Build classifier for latent models
    classifier = None
    if is_latent and c_kl_loss is not None:
        classifier = LatentClassifier(model, c_kl_loss, class_names=class_names, device=device)

    # Data
    train_loader, _, test_loader = build_loaders(
        class_roots, batch_train=tc["batch_size"],
        batch_stats=tc.get("batch_stats", tc["batch_size"]),
        batch_test=1, img_size=img_size,
    )
    sample_meta = build_test_sample_meta(test_loader.dataset, class_roots)

    # --- Compute normal score baseline from training data ---
    print("Computing normal score baseline from training data...")
    normal_scores = []
    with torch.no_grad():
        for xb, _ in train_loader:
            xb = xb.to(device)
            result = model(xb)
            if anomaly_map_mode == "cosine":
                amap = cosine_anomaly_map(result["teacher_feats"], result["student_feats"], img_size)
            else:
                amap = anomaly_map_from_feats(result["teacher_feats"], result["student_feats"],
                                              mu_stats, sd_stats, img_size)
            for b in range(xb.size(0)):
                amap_b = gaussian_filter(amap[b, 0].cpu().numpy().astype(np.float32), sigma=gaussian_sigma)
                if image_score_mode == "max":
                    normal_scores.append(float(np.max(amap_b)))
                else:
                    s, _ = topk_zscore_score(torch.from_numpy(amap_b))
                    normal_scores.append(s)

    normal_scores = np.array(normal_scores)
    normal_mean = float(np.mean(normal_scores))
    normal_std = float(np.std(normal_scores))
    normal_p95 = float(np.percentile(normal_scores, 95))
    normal_p99 = float(np.percentile(normal_scores, 99))
    print(f"  Normal scores: mean={normal_mean:.4f}, std={normal_std:.4f}, p95={normal_p95:.4f}, p99={normal_p99:.4f}")

    # Metric buffers
    per_class = {i: {"scores_px": [], "labels_px": [], "scores_img": [], "labels_img": [],
                      "amaps_pro": [], "masks_pro": []} for i in range(num_envs)}
    all_scores_px, all_labels_px = [], []
    all_scores_img, all_labels_img = [], []
    all_amaps_pro, all_masks_pro = [], []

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
                img_path, mvtec_root, env_id = sample_meta[gi]
                amap_b = gaussian_filter(amap[b, 0].cpu().numpy().astype(np.float32), sigma=gaussian_sigma)
                gt_b = get_mask_for_image(img_path, mvtec_root, img_size)
                label_img = int(gt_b.max().item() > 0)

                if image_score_mode == "max":
                    score_img = float(np.max(amap_b))
                else:
                    score_img, _ = topk_zscore_score(torch.from_numpy(amap_b))

                c = int(env_id)
                all_scores_px.append(amap_b.ravel())
                all_labels_px.append(gt_b.numpy().astype(int).ravel())
                all_scores_img.append(score_img)
                all_labels_img.append(label_img)

                mask_np = (gt_b.numpy() > 0.5).astype(np.uint8)
                all_amaps_pro.append(amap_b)
                all_masks_pro.append(mask_np)

                per_class[c]["scores_px"].append(amap_b.ravel())
                per_class[c]["labels_px"].append(gt_b.numpy().astype(int).ravel())
                per_class[c]["scores_img"].append(score_img)
                per_class[c]["labels_img"].append(label_img)
                per_class[c]["amaps_pro"].append(amap_b)
                per_class[c]["masks_pro"].append(mask_np)

                gi += 1

    # Compute metrics
    results = {
        "experiment": experiment_name,
        "checkpoint": str(ckpt_path),
        "timestamp": datetime.now().isoformat(),
        "config": {
            "bottleneck_type": bottleneck_type,
            "encoder_arch": mc.get("encoder_arch", "unknown"),
            "emb_dim": mc.get("emb_dim", "unknown"),
            "loss_type": tc.get("loss_type", "unknown"),
            "anomaly_map_mode": anomaly_map_mode,
            "image_score_mode": image_score_mode,
            "epochs": ckpt_data.get("info", {}).get("epochs_trained", tc["epochs"]),
            "lr": tc["lr"],
            "lambda_latent": lc.get("lambda_latent"),
            "lambda_center": lc.get("lambda_center"),
            "lambda_kl": lc.get("lambda_kl"),
            "lambda_inter": lc.get("lambda_inter"),
            "margin": lc.get("margin"),
        },
        "overall": {},
        "per_class": {},
    }

    # Overall AUROC
    scores_px = np.concatenate(all_scores_px)
    labels_px = np.concatenate(all_labels_px)
    scores_img = np.array(all_scores_img)
    labels_img = np.array(all_labels_img)

    if len(np.unique(labels_px)) > 1:
        results["overall"]["pixel_auroc"] = float(roc_auc_score(labels_px, scores_px))
    if len(np.unique(labels_img)) > 1:
        results["overall"]["image_auroc"] = float(roc_auc_score(labels_img, scores_img))

    # Overall PRO
    all_amaps_np = np.stack(all_amaps_pro)
    all_masks_np = np.stack(all_masks_pro)
    anom_idx = all_masks_np.reshape(all_masks_np.shape[0], -1).max(axis=1) > 0
    if anom_idx.sum() > 0:
        results["overall"]["pro_auc"] = float(compute_pro(all_masks_np[anom_idx], all_amaps_np[anom_idx]))

    # Per-class metrics
    for i in range(num_envs):
        cls_name = class_names[i]
        cls_results = {}

        if per_class[i]["scores_px"]:
            px_s = np.concatenate(per_class[i]["scores_px"])
            px_l = np.concatenate(per_class[i]["labels_px"])
            img_s = np.array(per_class[i]["scores_img"])
            img_l = np.array(per_class[i]["labels_img"])

            if len(np.unique(px_l)) > 1:
                cls_results["pixel_auroc"] = float(roc_auc_score(px_l, px_s))
            if len(np.unique(img_l)) > 1:
                cls_results["image_auroc"] = float(roc_auc_score(img_l, img_s))

            if per_class[i]["amaps_pro"]:
                amaps_i = np.stack(per_class[i]["amaps_pro"])
                masks_i = np.stack(per_class[i]["masks_pro"])
                anom_i = masks_i.reshape(masks_i.shape[0], -1).max(axis=1) > 0
                if anom_i.sum() > 0:
                    cls_results["pro_auc"] = float(compute_pro(masks_i[anom_i], amaps_i[anom_i]))

        cls_results["num_samples"] = len(per_class[i]["scores_img"])
        cls_results["num_anomalous"] = sum(per_class[i]["labels_img"])
        results["per_class"][cls_name] = cls_results

    # --- Anomaly classification (binary: normal vs anomalous) ---
    # Use reconstruction score thresholded against normal training distribution
    results["anomaly_classification"] = {
        "normal_score_mean": normal_mean,
        "normal_score_std": normal_std,
        "normal_score_p95": normal_p95,
        "normal_score_p99": normal_p99,
    }

    # Evaluate at multiple thresholds
    for thresh_name, threshold in [("p95", normal_p95), ("p99", normal_p99),
                                    ("optimal", None)]:
        if threshold is None:
            # Find threshold that maximizes F1 on test set
            from sklearn.metrics import f1_score
            best_f1, best_t = 0.0, normal_p95
            for t in np.linspace(normal_scores.min(), np.percentile(scores_img, 99), 200):
                preds = (scores_img > t).astype(int)
                f1 = f1_score(labels_img, preds, zero_division=0)
                if f1 > best_f1:
                    best_f1, best_t = f1, t
            threshold = best_t

        preds = (scores_img > threshold).astype(int)
        acc = float(accuracy_score(labels_img, preds))
        prec, rec, f1, _ = precision_recall_fscore_support(
            labels_img, preds, average="binary", zero_division=0
        )

        results["anomaly_classification"][f"threshold_{thresh_name}"] = {
            "threshold": float(threshold),
            "accuracy": acc,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "true_positives": int(((preds == 1) & (labels_img == 1)).sum()),
            "false_positives": int(((preds == 1) & (labels_img == 0)).sum()),
            "true_negatives": int(((preds == 0) & (labels_img == 0)).sum()),
            "false_negatives": int(((preds == 0) & (labels_img == 1)).sum()),
        }

    # Per-class anomaly classification at optimal threshold
    opt_threshold = results["anomaly_classification"]["threshold_optimal"]["threshold"]
    for i in range(num_envs):
        cls_name = class_names[i]
        if per_class[i]["scores_img"]:
            img_s = np.array(per_class[i]["scores_img"])
            img_l = np.array(per_class[i]["labels_img"])
            preds_c = (img_s > opt_threshold).astype(int)
            acc_c = float(accuracy_score(img_l, preds_c))
            prec_c, rec_c, f1_c, _ = precision_recall_fscore_support(
                img_l, preds_c, average="binary", zero_division=0
            )
            results["per_class"][cls_name]["anomaly_accuracy"] = acc_c
            results["per_class"][cls_name]["anomaly_precision"] = float(prec_c)
            results["per_class"][cls_name]["anomaly_recall"] = float(rec_c)
            results["per_class"][cls_name]["anomaly_f1"] = float(f1_c)

    # Product type classification accuracy (if latent)
    if classifier is not None:
        gt_labels = [meta[2] for meta in sample_meta]
        cls_eval = classifier.evaluate(test_loader, gt_labels)
        results["product_classification"] = {
            "accuracy": cls_eval["accuracy"],
        }

    # Save results
    results_path = Path(save_dir) / "eval_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"RESULTS: {experiment_name}")
    print(f"{'='*60}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"\nOverall AUROC:")
    for k, v in results["overall"].items():
        print(f"  {k}: {v:.4f}")

    print(f"\nAnomaly Classification (normal vs defective):")
    print(f"  Normal score baseline: mean={normal_mean:.4f}, std={normal_std:.4f}")
    for thresh_name in ["p95", "p99", "optimal"]:
        t = results["anomaly_classification"][f"threshold_{thresh_name}"]
        print(f"  @{thresh_name} (threshold={t['threshold']:.4f}):")
        print(f"    Accuracy={t['accuracy']:.4f}  Precision={t['precision']:.4f}  Recall={t['recall']:.4f}  F1={t['f1']:.4f}")
        print(f"    TP={t['true_positives']}  FP={t['false_positives']}  TN={t['true_negatives']}  FN={t['false_negatives']}")

    print(f"\nPer-class:")
    for cls_name, cls_r in results["per_class"].items():
        metrics_str = ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in cls_r.items())
        print(f"  {cls_name}: {metrics_str}")

    if "product_classification" in results:
        print(f"\nProduct type classification: {results['product_classification']['accuracy']:.4f}")

    print(f"\nResults saved to: {results_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
