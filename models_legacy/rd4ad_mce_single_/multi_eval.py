# multi_eval.py / test_latent_rd4ad_multiclass.py
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset
from PIL import Image
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

from model import RD4AD, Encoder, LatentOCBE, Decoder, EMB_DIM
from loaders import build_loaders
from utils import topk_zscore_score, compute_pro, anomaly_map_from_feats, compute_global_amap_stats
from visualization import save_overlay_rd4ad, save_scale_overlay

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ====== CONFIG ======
RUN_NAME = "rd4ad_mce_single_v3"
CKPT_PATH = f"results/{RUN_NAME}/{RUN_NAME}_final.pt"

MVTEC_CLASS_ROOTS = [
    "/home/data/mvtec/metal_nut",
    "/home/data/mvtec/bottle",
    "/home/data/mvtec/cable",
]

OUT_DIR     = f"results/{RUN_NAME}/eval_overlays/"
MAX_OVERLAY_IMAGES = 20
IMG_SIZE   = 256
BATCH_TEST = 1
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
# =====================




def get_mask_for_image(img_path: Path, mvtec_root: Path, img_size: int):
    """
    For a test image path like:
        mvtec_root/test/defect_type/000.png
    return a binary mask [H,W] tensor where 1 = defect, 0 = normal.
    """
    rel = img_path.relative_to(mvtec_root)
    parts = rel.parts
    defect_type = parts[1]

    if defect_type == "good":
        mask = np.zeros((img_size, img_size), dtype=np.uint8)
        return torch.from_numpy(mask).float()

    mask_name = img_path.stem + "_mask" + img_path.suffix
    mask_path = mvtec_root / "ground_truth" / defect_type / mask_name

    if not mask_path.is_file():
        mask = np.zeros((img_size, img_size), dtype=np.uint8)
        return torch.from_numpy(mask).float()

    m = Image.open(mask_path).convert("L")
    m = m.resize((img_size, img_size), resample=Image.NEAREST)
    m = np.array(m)
    m_bin = (m > 0).astype(np.uint8)
    return torch.from_numpy(m_bin).float()


def denormalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t  = torch.tensor(std).view(3, 1, 1)

    img = img_tensor.clone().cpu()
    img = img * std_t + mean_t
    img = torch.clamp(img, 0.0, 1.0)
    img = img.permute(1, 2, 0).numpy()
    return img
    

def save_overlay(img_tensor, amap_tensor, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    img_np = denormalize(img_tensor)      # [H,W,3]
    amap   = amap_tensor.cpu().numpy()    # [H,W]

    a_min, a_max = amap.min(), amap.max()
    if a_max > a_min:
        amap_norm = (amap - a_min) / (a_max - a_min)
    else:
        amap_norm = amap * 0.0

    plt.figure(figsize=(4, 4))
    plt.imshow(img_np)
    plt.imshow(amap_norm, cmap="jet", alpha=0.5, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(str(save_path), bbox_inches="tight", pad_inches=0)
    plt.close()


def build_test_sample_meta(test_ds, class_roots):
    """
    Build a flat list of (img_path, mvtec_root, env_id) aligned
    with the global sample index order used by DataLoader(test_ds).
    """
    class_roots = [Path(r) for r in class_roots]
    sample_meta = []

    if isinstance(test_ds, ConcatDataset):
        # Assume each sub-dataset is an ImageFolder for one mvtec class root
        if len(test_ds.datasets) != len(class_roots):
            raise ValueError(
                f"#sub-datasets ({len(test_ds.datasets)}) != #class_roots ({len(class_roots)})"
            )

        for env_id, (root, ds) in enumerate(zip(class_roots, test_ds.datasets)):
            # ds is an ImageFolder: ds.samples is List[(path, class_idx)]
            for img_path, cls in ds.samples:
                sample_meta.append((Path(img_path), root, env_id))
    else:
        # Single-class ImageFolder
        if len(class_roots) != 1:
            raise ValueError(
                "Single test dataset but multiple class_roots provided."
            )
        root = class_roots[0]
        env_id = 0
        for img_path, cls in test_ds.samples:
            sample_meta.append((Path(img_path), root, env_id))

    return sample_meta


def main():
    ckpt = torch.load(CKPT_PATH, map_location=device)

    encoder = Encoder(pretrained=True)
    ocbe    = LatentOCBE(emb_dim=EMB_DIM)
    decoder = Decoder(emb_dim=EMB_DIM)
    model   = RD4AD(encoder, decoder, ocbe).to(device)

    model.encoder.load_state_dict(ckpt["encoder"])
    model.ocbe.load_state_dict(ckpt["ocbe"])
    model.decoder.load_state_dict(ckpt["decoder"])
    model.eval()

    mu_stats = {k: v.to(device) for k, v in ckpt["mu"].items()}
    sd_stats = {k: v.to(device) for k, v in ckpt["sd"].items()}

    train_loader, stats_loader, test_loader = build_loaders(
        MVTEC_CLASS_ROOTS,
        batch_train=16,
        batch_stats=16,
        batch_test=BATCH_TEST,
        img_size=IMG_SIZE,
        num_workers=4,
    )
    test_ds = test_loader.dataset
    sample_meta = build_test_sample_meta(test_ds, MVTEC_CLASS_ROOTS)

    # Per-class metric buffers (env_id = 0..len(MVTEC_CLASS_ROOTS)-1)
    num_envs = len(MVTEC_CLASS_ROOTS)
    per_class_scores_px  = {i: [] for i in range(num_envs)}
    per_class_labels_px  = {i: [] for i in range(num_envs)}
    per_class_scores_img = {i: [] for i in range(num_envs)}
    per_class_labels_img = {i: [] for i in range(num_envs)}

    # PRO buffers (store full maps)
    all_amaps_pro = []
    all_masks_pro = []
    per_class_amaps_pro = {i: [] for i in range(num_envs)}
    per_class_masks_pro = {i: [] for i in range(num_envs)}

    # Overall buffers
    all_scores_px, all_labels_px = [], []
    all_scores_img, all_labels_img = [], []

    # overlays_done = 0
    overlays_done = [0 for i in range(num_envs)]
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)


    # pick a stable scale for visualization
    ckpt = torch.load(CKPT_PATH, map_location=device)
    amap_stats = ckpt.get("amap", None)
    scale = None
    if amap_stats is not None:
        scale = amap_stats.get("p99", None) or amap_stats.get("p995", None) or amap_stats.get("max", None)

    print(f'SCALE: {scale}')
    
    with torch.no_grad():
        global_idx = 0
        for batch_idx, (xb, _) in enumerate(test_loader):
            xb = xb.to(device)
    
            teacher_feats, student_feats, _, _ = model(xb)
            amap = anomaly_map_from_feats(teacher_feats, student_feats, mu_stats, sd_stats)
    
            B = xb.size(0)
            for b in range(B):
                if global_idx >= len(sample_meta):
                    break
    
                img_path, mvtec_root, env_id = sample_meta[global_idx]
    
                amap_b = amap[b, 0].cpu()                         # [H,W]
                gt_b   = get_mask_for_image(img_path, mvtec_root, IMG_SIZE)  # [H,W]
    
                label_img = int(gt_b.max().item() > 0)
    
                # ----- choose ONE image score -----
                # Option A (RD4AD-ish): max over map
                score_img = amap_b.max().item()
    
                # Option B: top-k zscore score (uncomment if desired)
                # score_img, sparse_map_b = topk_zscore_score(amap_b, k_frac=0.01)  # 1%
    
                # Overall buffers
                all_scores_px.append(amap_b.view(-1))
                all_labels_px.append(gt_b.view(-1))
                all_scores_img.append(score_img)
                all_labels_img.append(label_img)
    
                # Per-class buffers
                c = int(env_id)
                per_class_scores_px[c].append(amap_b.view(-1))
                per_class_labels_px[c].append(gt_b.view(-1))
                per_class_scores_img[c].append(score_img)
                per_class_labels_img[c].append(label_img)
    
                # PRO buffers (often smoothed)
                amap_np = amap_b.numpy().astype(np.float32)
                amap_np = gaussian_filter(amap_np, sigma=4)
                mask_np = (gt_b.numpy() > 0.5).astype(np.uint8)
    
                all_amaps_pro.append(amap_np)
                all_masks_pro.append(mask_np)
                per_class_amaps_pro[c].append(amap_np)
                per_class_masks_pro[c].append(mask_np)
    
                # overlays
                if overlays_done[c] < MAX_OVERLAY_IMAGES:
                    # save_path = out_dir / f"gidx{global_idx:06d}_cls{c}.png"
                    # save_overlay_rd4ad(xb[b].cpu(), amap_b, str(save_path), sigma=4.0)
                    save_path = out_dir / f"scale_test_{batch_idx:04d}_idx{b}_cls{env_id}.png"
                    save_scale_overlay(xb[b].cpu(), amap_b, save_path, scale=scale)
                    overlays_done[c] += 1
    
                global_idx += 1


                # overlays for first N images
                # if overlays_done[env_id] < MAX_OVERLAY_IMAGES:
                    # save_path = out_dir / f"test_{batch_idx:04d}_idx{b}_cls{env_id}.png"

                    # save_overlay_rd4ad(xb[b].cpu(), amap_b, str(save_path)+"_rd4ad.png", sigma=4.0)
                    
                    # save_overlay(xb[b].cpu(), amap_b, save_path)
                    # save_overlay(xb[b].cpu(), sparse_map_b, save_path)
                    # save_scale_overlay(xb[b].cpu(), amap_b, save_path, scale=scale)
                    # overlays_done[env_id] += 1

    # ----- PRO (overall) -----
    all_amaps_pro_np = np.stack(all_amaps_pro, axis=0)   # (N,H,W)
    all_masks_pro_np = np.stack(all_masks_pro, axis=0)   # (N,H,W)
    
    # RD4AD typically reports PRO only on anomalous samples; do that:
    anom_idx = all_masks_pro_np.reshape(all_masks_pro_np.shape[0], -1).max(axis=1) > 0
    
    print("\n========== PRO-AUC (FPR<0.3) ==========")
    if anom_idx.sum() > 0:
        pro_overall = compute_pro(all_masks_pro_np[anom_idx], all_amaps_pro_np[anom_idx], num_th=200)
        print(f"Overall PRO-AUC: {pro_overall:.4f}")
    else:
        print("No anomalous samples found; PRO undefined.")


    print("\n========== PER-CLASS PRO-AUC (FPR<0.3) ==========")
    for i, root in enumerate(MVTEC_CLASS_ROOTS):
        if len(per_class_amaps_pro[i]) == 0:
            continue
        amaps_i = np.stack(per_class_amaps_pro[i], axis=0)
        masks_i = np.stack(per_class_masks_pro[i], axis=0)
    
        anom_i = masks_i.reshape(masks_i.shape[0], -1).max(axis=1) > 0
        print(f"\nClass {i}: {root}")
        if anom_i.sum() > 0:
            pro_i = compute_pro(masks_i[anom_i], amaps_i[anom_i], num_th=200)
            print(f"  PRO-AUC: {pro_i:.4f}")
        else:
            print("  No anomalous samples; PRO undefined.")
    
    # ----- Overall AUROC -----
    scores_px = torch.cat(all_scores_px).numpy()
    labels_px = torch.cat(all_labels_px).numpy()
    scores_img = np.array(all_scores_img)
    labels_img = np.array(all_labels_img)

    print("\n========== OVERALL AUROC ==========")
    if len(np.unique(labels_px)) > 1:
        print(f"Pixel-level AUROC: {roc_auc_score(labels_px, scores_px):.4f}")
    else:
        print("Pixel labels are constant; AUROC undefined.")

    if len(np.unique(labels_img)) > 1:
        print(f"Image-level AUROC: {roc_auc_score(labels_img, scores_img):.4f}")
    else:
        print("Image labels are constant; AUROC undefined.")

    # ----- Per-class AUROC -----
    print("\n========== PER-CLASS AUROC ==========")
    for i, root in enumerate(MVTEC_CLASS_ROOTS):
        if len(per_class_scores_px[i]) == 0:
            continue

        px_scores = torch.cat(per_class_scores_px[i]).numpy()
        px_labels = torch.cat(per_class_labels_px[i]).numpy()
        img_scores = np.array(per_class_scores_img[i])
        img_labels = np.array(per_class_labels_img[i])

        print(f"\nClass {i}: {root}")
        if len(np.unique(px_labels)) > 1:
            print(f"  Pixel AUROC: {roc_auc_score(px_labels, px_scores):.4f}")
        else:
            print("  Pixel labels constant; AUROC undefined.")

        if len(np.unique(img_labels)) > 1:
            print(f"  Image AUROC: {roc_auc_score(img_labels, img_scores):.4f}")
        else:
            print("  Image labels constant; AUROC undefined.")


if __name__ == "__main__":
    main()
