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

from model import RD4AD, Encoder, LatentOCBE, Decoder, EMB_DIM
from loaders import build_loaders
from utils import topk_zscore_score

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ====== CONFIG ======
CKPT_PATH = "results/rd4ad_mce_v2/rd4ad_mce_v2_ep200.pt"

MVTEC_CLASS_ROOTS = [
    "/home/data/mvtec/metal_nut",
    "/home/data/mvtec/bottle",
    "/home/data/mvtec/cable",
]

OUT_DIR     = "results/rd4ad_mce_v2/eval_overlays/"
MAX_OVERLAY_IMAGES = 20
IMG_SIZE   = 256
BATCH_TEST = 1
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
# =====================


def anomaly_map_from_feats(teacher_feats, student_feats, mu_stats, sd_stats, img_size=IMG_SIZE):
    """
    Build anomaly map from teacher/student feature differences across L2/L3/L4.
    Returns [B,1,H,W] upsampled to img_size.
    """
    layers = ["L2", "L3", "L4"]
    amap_list = []

    for name in layers:
        T = teacher_feats[name]
        S = student_feats[name]

        mu_k = mu_stats[name].to(T.device)[None, :, None, None]
        sd_k = sd_stats[name].to(T.device)[None, :, None, None]

        Tn = (T - mu_k) / sd_k
        Sn = (S - mu_k) / sd_k

        diff = (Sn - Tn) ** 2
        score = diff.mean(dim=1, keepdim=True)

        score_up = F.interpolate(
            score, size=(img_size, img_size), mode="bilinear", align_corners=False
        )
        amap_list.append(score_up)

    return torch.stack(amap_list, dim=0).mean(dim=0)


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

    # Overall buffers
    all_scores_px, all_labels_px = [], []
    all_scores_img, all_labels_img = [], []

    # overlays_done = 0
    overlays_done = [0 for i in range(num_envs)]
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    with torch.no_grad():
        global_idx = 0
        for batch_idx, (xb, _) in enumerate(test_loader):   # ignore labels from ImageFolder
            xb = xb.to(device)

            teacher_feats, student_feats, _, _ = model(xb)
            amap = anomaly_map_from_feats(teacher_feats, student_feats, mu_stats, sd_stats)

            B = xb.size(0)
            for b in range(B):
                if global_idx >= len(sample_meta):
                    break

                img_path, mvtec_root, env_id = sample_meta[global_idx]

                # amap_b = amap[b, 0].cpu()
                # gt_b   = get_mask_for_image(img_path, mvtec_root, IMG_SIZE)

                # score_img = amap_b.max().item()
                # label_img = int(gt_b.max().item() > 0)

                amap_b = amap[b, 0].cpu()
                gt_b   = get_mask_for_image(img_path, mvtec_root, IMG_SIZE)

                score_img, sparse_map_b = topk_zscore_score(amap_b, k_frac=0.01) # selects top 1%
                label_img = int(gt_b.max().item() > 0)

                # Overall
                all_scores_px.append(amap_b.view(-1))
                all_labels_px.append(gt_b.view(-1))
                all_scores_img.append(score_img)
                all_labels_img.append(label_img)

                # Per-env-class
                c = int(env_id)
                per_class_scores_px[c].append(amap_b.view(-1))
                per_class_labels_px[c].append(gt_b.view(-1))
                per_class_scores_img[c].append(score_img)
                per_class_labels_img[c].append(label_img)

                global_idx += 1

                # overlays for first N images
                if overlays_done[env_id] < MAX_OVERLAY_IMAGES:
                    save_path = out_dir / f"test_{batch_idx:04d}_idx{b}_cls{env_id}.png"
                    # save_overlay(xb[b].cpu(), amap_b, save_path)
                    save_overlay(xb[b].cpu(), sparse_map_b, save_path)
                    overlays_done[env_id] += 1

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
