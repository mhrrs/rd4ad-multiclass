import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from PIL import Image

from model import RD4AD, Encoder, LatentOCBE, Decoder, EMB_DIM
from loaders import build_loaders

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ====== CONFIG ======
CKPT_PATH = "results/rd4ad_mce_single_class/rd4ad_mce_single_class_ep200.pt"  # change as needed
MVTEC_CLASS_ROOT = os.getenv(
    "MVTEC_CLASS_ROOT",
    "/home/data/mvtec/metal_nut",  # change to your path
)
IMG_SIZE    = 256
BATCH_TEST  = 1
MAX_OVERLAY_IMAGES = 64
OUT_DIR     = "eval_overlays/metal_nut_rd4ad"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
# =====================


def denormalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t  = torch.tensor(std).view(3, 1, 1)

    img = img_tensor.clone().cpu()
    img = img * std_t + mean_t
    img = torch.clamp(img, 0.0, 1.0)
    img = img.permute(1, 2, 0).numpy()
    return img


def anomaly_map_from_feats(teacher_feats, student_feats, mu, sd, img_size=IMG_SIZE):
    """
    Build anomaly map from teacher/student feature differences across L2/L3/L4.
    Returns [B,1,H,W] upsampled to img_size.
    """
    layers = ["L2", "L3", "L4"]
    amap_list = []

    for name in layers:
        T = teacher_feats[name]
        S = student_feats[name]

        mu_k = mu[name].to(T.device)[None, :, None, None]
        sd_k = sd[name].to(T.device)[None, :, None, None]

        Tn = (T - mu_k) / sd_k
        Sn = (S - mu_k) / sd_k

        diff = (Sn - Tn) ** 2             # [B,C,H,W]
        score = diff.mean(dim=1, keepdim=True)  # [B,1,H,W]

        score_up = F.interpolate(
            score,
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
        )
        amap_list.append(score_up)

    amap = torch.stack(amap_list, dim=0).mean(dim=0)  # [B,1,H,W]
    return amap


def get_mask_for_image(img_path: Path, mvtec_root: Path, img_size: int):
    """
    For a test image path like:
        mvtec_root/test/defect_type/000.png
    return a binary mask [H,W] tensor where 1 = defect, 0 = normal.
    Good images have no mask; we return all zeros.
    """
    rel = img_path.relative_to(mvtec_root)  # e.g. test/bent/000.png
    parts = rel.parts
    # parts[0] = "test", parts[1] = defect_type or "good"
    defect_type = parts[1]

    # good images: no mask; all zeros
    if defect_type == "good":
        mask = np.zeros((img_size, img_size), dtype=np.uint8)
        return torch.from_numpy(mask).float()

    # ground_truth/defect_type/000_mask.png
    mask_name = img_path.stem + "_mask" + img_path.suffix
    mask_path = mvtec_root / "ground_truth" / defect_type / mask_name

    if not mask_path.is_file():
        # safety: if mask missing, treat as all zeros
        mask = np.zeros((img_size, img_size), dtype=np.uint8)
        return torch.from_numpy(mask).float()

    m = Image.open(mask_path).convert("L")
    m = m.resize((img_size, img_size), resample=Image.NEAREST)
    m = np.array(m)
    # masks are 0 or 255 typically; treat >0 as defect
    m_bin = (m > 0).astype(np.uint8)
    return torch.from_numpy(m_bin).float()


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


def main():
    mvtec_root = Path(MVTEC_CLASS_ROOT)
    print("=" * 53)
    print(mvtec_root)

    # ----- Load checkpoint -----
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

    mu = {k: v.to(device) for k, v in ckpt["mu"].items()}
    sd = {k: v.to(device) for k, v in ckpt["sd"].items()}

    # ----- Data -----
    train_loader, stats_loader, test_loader = build_loaders(
        MVTEC_CLASS_ROOT,
        batch_train=16,
        batch_stats=16,
        batch_test=BATCH_TEST,
        img_size=IMG_SIZE,
        num_workers=4,
    )
    test_ds = test_loader.dataset  # ImageFolder

    # ----- Collect scores + labels over all pixels -----
    all_scores = []
    all_labels = []

    overlays_done = 0
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        global_idx = 0
        for batch_idx, (xb, yb) in enumerate(test_loader):
            xb = xb.to(device, non_blocking=True)
            teacher_feats, student_feats, _, _ = model(xb)
            amap = anomaly_map_from_feats(
                teacher_feats, student_feats, mu, sd, img_size=IMG_SIZE
            )  # [B,1,H,W]

            B = xb.size(0)
            for b in range(B):
                if global_idx >= len(test_ds):
                    break

                img_path, cls = test_ds.samples[global_idx]
                img_path = Path(img_path)

                # anomaly map [H,W]
                amap_b = amap[b, 0].cpu()

                # ground truth mask [H,W], 0/1
                gt_b = get_mask_for_image(img_path, mvtec_root, IMG_SIZE)

                # flatten and collect
                all_scores.append(amap_b.view(-1))
                all_labels.append(gt_b.view(-1))

                # overlays for first N images
                if overlays_done < MAX_OVERLAY_IMAGES:
                    save_path = out_dir / f"test_{batch_idx:04d}_idx{b}_cls{cls}.png"
                    save_overlay(xb[b].cpu(), amap_b, save_path)
                    overlays_done += 1

                global_idx += 1

    scores = torch.cat(all_scores, dim=0)   # [N_pixels]
    labels = torch.cat(all_labels, dim=0)   # [N_pixels], 0/1

    # ----- Choose threshold that maximizes pixel accuracy (oracle upper bound) -----
    # For RD4AD-style tables you'd usually report threshold-free AUROC,
    # but here we follow your request and maximize pixel accuracy.

    # sample thresholds via quantiles to avoid sweeping all unique scores
    quantiles = torch.linspace(0.0, 1.0, steps=101)
    ths = torch.quantile(scores, quantiles)

    best_acc = -1.0
    best_th  = None

    with torch.no_grad():
        for th in ths:
            pred = (scores > th).float()
            correct = (pred == labels).float().mean().item()
            if correct > best_acc:
                best_acc = correct
                best_th = th.item()

    print(f"Best pixel accuracy (oracle on test): {best_acc*100:.2f}% at threshold {best_th:.6f}")

    # If you want, you can also compute accuracy at this threshold per-image.
    # But the global number above is what you asked for.

    print(f"Saved {overlays_done} overlays to: {out_dir}")


if __name__ == "__main__":
    main()
