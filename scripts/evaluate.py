"""
Unified evaluation script. Computes AUROC, PRO-AUC, saves overlays with
classification and anomaly labels on each image.

Supports both official (cosine anomaly map + max scoring) and custom
(whitened MSE + topk_zscore) modes via config.

Usage:
    python scripts/evaluate.py --config configs/rd4ad_official.yaml --checkpoint results/rd4ad_official/rd4ad_official_final.pt
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rd4ad.models import build_rd4ad
from rd4ad.losses import C_KL_Loss
from rd4ad.data import build_loaders
from rd4ad.evaluation import (
    anomaly_map_from_feats, cosine_anomaly_map, topk_zscore_score, compute_pro,
)
from rd4ad.evaluation.metrics import get_mask_for_image, build_test_sample_meta
from rd4ad.evaluation.classifier import LatentClassifier
from rd4ad.visualization import save_scale_overlay, save_overlay_rd4ad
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
    out_dir = Path(save_dir) / "eval_overlays"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    bottleneck_type = mc.get("bottleneck_type", "official")
    is_latent = bottleneck_type in ("latent", "latent_official")
    is_official = bottleneck_type in ("official", "latent_official")
    img_size = tc.get("img_size", 256)
    class_roots = dc["mvtec_roots"]
    class_names = [Path(r).name for r in class_roots]
    num_envs = len(class_roots)

    # Eval mode config
    anomaly_map_mode = ec.get("anomaly_map_mode", "cosine" if is_official else "whitened_mse")
    image_score_mode = ec.get("image_score_mode", "max" if is_official else "topk_zscore")
    gaussian_sigma = ec.get("gaussian_sigma", 4)

    print(f"Anomaly map: {anomaly_map_mode} | Image score: {image_score_mode} | Sigma: {gaussian_sigma}")

    # Build model and load checkpoint
    model = build_rd4ad(config).to(device)

    c_kl_loss = None
    if is_latent:
        num_classes = lc.get("num_classes", num_envs)
        c_kl_loss = C_KL_Loss(
            num_classes=num_classes,
            feat_dim=mc.get("emb_dim", 512),
            lambda_center=lc.get("lambda_center", 0.5),
            lambda_kl=lc.get("lambda_kl", 0.01),
            lambda_inter=lc.get("lambda_inter", 1.0),
            margin=lc.get("margin", 1.0),
        ).to(device)

    ckpt_data = load_checkpoint(ckpt_path, model, device, c_kl_loss=c_kl_loss)
    mu_stats = ckpt_data["mu_stats"]
    sd_stats = ckpt_data["sd_stats"]
    amap_stats = ckpt_data.get("amap_stats")
    model.eval()

    # Build classifier for latent models
    classifier = None
    if is_latent and c_kl_loss is not None:
        classifier = LatentClassifier(model, c_kl_loss, class_names=class_names, device=device)

    # Scale for visualization
    scale = None
    if amap_stats:
        scale = amap_stats.get("p99") or amap_stats.get("max")

    # Data
    _, _, test_loader = build_loaders(
        class_roots,
        batch_train=tc["batch_size"],
        batch_stats=tc.get("batch_stats", tc["batch_size"]),
        batch_test=tc.get("batch_test", 1),
        img_size=img_size,
    )
    sample_meta = build_test_sample_meta(test_loader.dataset, class_roots)

    # Metric buffers
    per_class_scores_px = {i: [] for i in range(num_envs)}
    per_class_labels_px = {i: [] for i in range(num_envs)}
    per_class_scores_img = {i: [] for i in range(num_envs)}
    per_class_labels_img = {i: [] for i in range(num_envs)}
    per_class_amaps_pro = {i: [] for i in range(num_envs)}
    per_class_masks_pro = {i: [] for i in range(num_envs)}

    all_scores_px, all_labels_px = [], []
    all_scores_img, all_labels_img = [], []
    all_amaps_pro, all_masks_pro = [], []

    overlays_done = [0] * num_envs
    max_overlays = ec.get("max_overlay_images", 20)

    with torch.no_grad():
        global_idx = 0
        for batch_idx, (xb, _) in enumerate(test_loader):
            xb = xb.to(device)
            result = model(xb)
            teacher_feats = result["teacher_feats"]
            student_feats = result["student_feats"]

            # Compute anomaly map based on mode
            if anomaly_map_mode == "cosine":
                amap = cosine_anomaly_map(teacher_feats, student_feats, img_size)
            else:
                amap = anomaly_map_from_feats(teacher_feats, student_feats, mu_stats, sd_stats, img_size)

            # Classify if latent model
            pred_classes, distances, confidences = None, None, None
            if classifier is not None:
                pred_classes, distances, confidences = classifier.predict(xb)

            B = xb.size(0)
            for b in range(B):
                if global_idx >= len(sample_meta):
                    break

                img_path, mvtec_root, env_id = sample_meta[global_idx]
                amap_b = amap[b, 0].cpu()
                gt_b = get_mask_for_image(img_path, mvtec_root, img_size)
                label_img = int(gt_b.max().item() > 0)

                # Apply gaussian smoothing (official uses sigma=4)
                amap_smoothed = gaussian_filter(amap_b.numpy().astype(np.float32), sigma=gaussian_sigma)

                # Image-level anomaly score
                if image_score_mode == "max":
                    score_img = float(np.max(amap_smoothed))
                else:
                    score_img, _ = topk_zscore_score(
                        torch.from_numpy(amap_smoothed),
                        k_frac=ec.get("topk_frac", 0.01)
                    )

                # Overall buffers (use smoothed anomaly map for pixel metrics)
                all_scores_px.append(amap_smoothed.ravel())
                all_labels_px.append(gt_b.numpy().astype(int).ravel())
                all_scores_img.append(score_img)
                all_labels_img.append(label_img)

                # Per-class buffers
                c = int(env_id)
                per_class_scores_px[c].append(amap_smoothed.ravel())
                per_class_labels_px[c].append(gt_b.numpy().astype(int).ravel())
                per_class_scores_img[c].append(score_img)
                per_class_labels_img[c].append(label_img)

                # PRO buffers
                mask_np = (gt_b.numpy() > 0.5).astype(np.uint8)
                all_amaps_pro.append(amap_smoothed)
                all_masks_pro.append(mask_np)
                per_class_amaps_pro[c].append(amap_smoothed)
                per_class_masks_pro[c].append(mask_np)

                # Overlays with classification and anomaly labels
                if overlays_done[c] < max_overlays:
                    is_anomalous = "ANOMALY" if label_img else "NORMAL"
                    title = f"GT: {class_names[c]} | {is_anomalous} | Score: {score_img:.2f}"

                    if pred_classes is not None:
                        pred_name = class_names[pred_classes[b].item()]
                        conf = confidences[b, pred_classes[b]].item()
                        correct = "OK" if pred_classes[b].item() == env_id else "WRONG"
                        title = f"GT: {class_names[c]} | Pred: {pred_name} ({conf:.0%}) [{correct}]\n{is_anomalous} | Score: {score_img:.2f}"

                    save_path = out_dir / f"cls{c}_{class_names[c]}_{overlays_done[c]:03d}.png"
                    save_scale_overlay(xb[b].cpu(), torch.from_numpy(amap_smoothed),
                                       save_path, scale=scale, title_text=title)
                    overlays_done[c] += 1

                global_idx += 1

    # PRO-AUC
    all_amaps_np = np.stack(all_amaps_pro, axis=0)
    all_masks_np = np.stack(all_masks_pro, axis=0)
    anom_idx = all_masks_np.reshape(all_masks_np.shape[0], -1).max(axis=1) > 0

    print("\n========== PRO-AUC (FPR<0.3) ==========")
    if anom_idx.sum() > 0:
        pro_overall = compute_pro(all_masks_np[anom_idx], all_amaps_np[anom_idx])
        print(f"Overall PRO-AUC: {pro_overall:.4f}")
    else:
        print("No anomalous samples; PRO undefined.")

    print("\n========== PER-CLASS PRO-AUC ==========")
    for i, root in enumerate(class_roots):
        if not per_class_amaps_pro[i]:
            continue
        amaps_i = np.stack(per_class_amaps_pro[i])
        masks_i = np.stack(per_class_masks_pro[i])
        anom_i = masks_i.reshape(masks_i.shape[0], -1).max(axis=1) > 0
        print(f"\n  {class_names[i]}:")
        if anom_i.sum() > 0:
            print(f"    PRO-AUC: {compute_pro(masks_i[anom_i], amaps_i[anom_i]):.4f}")
        else:
            print("    No anomalous samples.")

    # AUROC
    scores_px = np.concatenate(all_scores_px)
    labels_px = np.concatenate(all_labels_px)
    scores_img = np.array(all_scores_img)
    labels_img = np.array(all_labels_img)

    print("\n========== OVERALL AUROC ==========")
    if len(np.unique(labels_px)) > 1:
        print(f"  Pixel-level AUROC: {roc_auc_score(labels_px, scores_px):.4f}")
    if len(np.unique(labels_img)) > 1:
        print(f"  Image-level AUROC: {roc_auc_score(labels_img, scores_img):.4f}")

    print("\n========== PER-CLASS AUROC ==========")
    for i in range(num_envs):
        if not per_class_scores_px[i]:
            continue
        px_s = np.concatenate(per_class_scores_px[i])
        px_l = np.concatenate(per_class_labels_px[i])
        img_s = np.array(per_class_scores_img[i])
        img_l = np.array(per_class_labels_img[i])

        print(f"\n  {class_names[i]}:")
        if len(np.unique(px_l)) > 1:
            print(f"    Pixel AUROC: {roc_auc_score(px_l, px_s):.4f}")
        if len(np.unique(img_l)) > 1:
            print(f"    Image AUROC: {roc_auc_score(img_l, img_s):.4f}")

    # Anomaly detection F1 (binary: normal vs anomalous)
    if len(np.unique(labels_img)) > 1:
        fpr, tpr, thresholds = roc_curve(labels_img, scores_img)
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        best_thresh = thresholds[best_idx]
        preds_img = (scores_img >= best_thresh).astype(int)

        print(f"\n========== ANOMALY DETECTION (threshold={best_thresh:.4f}) ==========")
        print(f"  Precision: {precision_score(labels_img, preds_img):.4f}")
        print(f"  Recall:    {recall_score(labels_img, preds_img):.4f}")
        print(f"  F1:        {f1_score(labels_img, preds_img):.4f}")
        n_total = len(labels_img)
        n_correct = (preds_img == labels_img).sum()
        print(f"  Accuracy:  {n_correct / n_total:.4f} ({n_correct}/{n_total})")

        print(f"\n========== PER-CLASS ANOMALY F1 ==========")
        for i in range(num_envs):
            if not per_class_scores_img[i]:
                continue
            img_s = np.array(per_class_scores_img[i])
            img_l = np.array(per_class_labels_img[i])
            if len(np.unique(img_l)) < 2:
                print(f"\n  {class_names[i]}: only one label present, skipping")
                continue
            preds_i = (img_s >= best_thresh).astype(int)
            print(f"\n  {class_names[i]}:")
            print(f"    Precision: {precision_score(img_l, preds_i):.4f}")
            print(f"    Recall:    {recall_score(img_l, preds_i):.4f}")
            print(f"    F1:        {f1_score(img_l, preds_i):.4f}")

    # Per-class optimal thresholds (class-aware anomaly detection)
    if len(np.unique(labels_img)) > 1 and num_envs > 1:
        print(f"\n========== PER-CLASS THRESHOLDS (class-aware) ==========")
        all_preds_perclass = np.zeros_like(labels_img)
        class_thresholds = {}
        for i in range(num_envs):
            if not per_class_scores_img[i]:
                continue
            img_s = np.array(per_class_scores_img[i])
            img_l = np.array(per_class_labels_img[i])
            if len(np.unique(img_l)) < 2:
                continue
            fpr_i, tpr_i, thresh_i = roc_curve(img_l, img_s)
            j_i = tpr_i - fpr_i
            best_i = np.argmax(j_i)
            class_thresholds[i] = thresh_i[best_i]
            preds_i = (img_s >= thresh_i[best_i]).astype(int)
            print(f"\n  {class_names[i]} (threshold={thresh_i[best_i]:.4f}):")
            print(f"    Precision: {precision_score(img_l, preds_i):.4f}")
            print(f"    Recall:    {recall_score(img_l, preds_i):.4f}")
            print(f"    F1:        {f1_score(img_l, preds_i):.4f}")

        # Aggregate: apply each class's own threshold
        offset = 0
        for i in range(num_envs):
            n_i = len(per_class_scores_img[i])
            if i in class_thresholds:
                img_s = np.array(per_class_scores_img[i])
                all_preds_perclass[offset:offset+n_i] = (img_s >= class_thresholds[i]).astype(int)
            offset += n_i
        print(f"\n  OVERALL (class-aware thresholds):")
        print(f"    Precision: {precision_score(labels_img, all_preds_perclass):.4f}")
        print(f"    Recall:    {recall_score(labels_img, all_preds_perclass):.4f}")
        print(f"    F1:        {f1_score(labels_img, all_preds_perclass):.4f}")
        n_correct_pc = (all_preds_perclass == labels_img).sum()
        print(f"    Accuracy:  {n_correct_pc / len(labels_img):.4f} ({n_correct_pc}/{len(labels_img)})")

    # Classification accuracy (if latent)
    if classifier is not None:
        gt_labels = [meta[2] for meta in sample_meta]
        cls_results = classifier.evaluate(test_loader, gt_labels)
        print(f"\n========== CLASSIFICATION ==========")
        print(f"  Accuracy: {cls_results['accuracy']:.4f}")
        print(f"\n{cls_results['classification_report']}")

    print(f"\nOverlays saved to: {out_dir}")


if __name__ == "__main__":
    main()
