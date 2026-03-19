# test_latent_rd4ad.py
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
from sklearn.metrics import roc_auc_score

from model import RD4AD, Encoder, LatentOCBE, Decoder, EMB_DIM
from utils import build_loaders

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ====== CONFIG ======
# e.g. "results/rd4ad_mce_v1/rd4ad_mce_v1_final.pt" or an epoch ckpt
CKPT_PATH = "results/rd4ad_mce_single_class/rd4ad_mce_single_class_ep300.pt"

MVTEC_CLASS_ROOT = os.getenv(
    "MVTEC_CLASS_ROOT",
    "/home/data/mvtec/metal_nut",  # change to your path
)
IMG_SIZE   = 256
BATCH_TEST = 1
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

        diff = (Sn - Tn) ** 2                   # [B,C,H,W]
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
    defect_type = parts[1]  # "good" or defect subtype

    # good images: no mask; all zeros
    if defect_type == "good":
        mask = np.zeros((img_size, img_size), dtype=np.uint8)
        return torch.from_numpy(mask).float()

    # ground_truth/defect_type/000_mask.png
    mask_name = img_path.stem + "_mask" + img_path.suffix
    mask_path = mvtec_root / "ground_truth" / defect_type / mask_name

    if not mask_path.is_file():
        # safety: treat as all zeros if missing
        mask = np.zeros((img_size, img_size), dtype=np.uint8)
        return torch.from_numpy(mask).float()

    m = Image.open(mask_path).convert("L")
    m = m.resize((img_size, img_size), resample=Image.NEAREST)
    m = np.array(m)
    m_bin = (m > 0).astype(np.uint8)  # 1 where defect
    return torch.from_numpy(m_bin).float()


def main():
    mvtec_root = Path(MVTEC_CLASS_ROOT)
    print("=" * 53)
    print(mvtec_root)

    # ----- Load checkpoint -----
    ckpt = torch.load(CKPT_PATH, map_location=device)

    # ----- Rebuild model -----
    encoder = Encoder(pretrained=True)
    ocbe    = LatentOCBE(emb_dim=EMB_DIM)
    decoder = Decoder(emb_dim=EMB_DIM)

    model = RD4AD(encoder=encoder, decoder=decoder, ocbe=ocbe).to(device)

    model.encoder.load_state_dict(ckpt["encoder"])
    model.ocbe.load_state_dict(ckpt["ocbe"])
    model.decoder.load_state_dict(ckpt["decoder"])
    model.eval()

    # teacher whitening stats
    mu_stats = {k: v.to(device) for k, v in ckpt["mu"].items()}
    sd_stats = {k: v.to(device) for k, v in ckpt["sd"].items()}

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

    # ----- Collect pixel-wise scores + labels -----
    all_scores_px = []
    all_labels_px = []

    # ----- Collect image-wise scores + labels -----
    all_scores_img = []
    all_labels_img = []

    with torch.no_grad():
        global_idx = 0
        for xb, yb in test_loader:
            xb = xb.to(device, non_blocking=True)

            # RD4AD with latent OCBE: we ignore mu_latent/logvar_latent at test time
            teacher_feats, student_feats, mu_latent, logvar_latent = model(xb)

            amap = anomaly_map_from_feats(
                teacher_feats, student_feats, mu_stats, sd_stats, img_size=IMG_SIZE
            )  # [B,1,H,W]

            B = xb.size(0)
            for b in range(B):
                if global_idx >= len(test_ds):
                    break

                img_path, cls = test_ds.samples[global_idx]
                img_path = Path(img_path)

                amap_b = amap[b, 0].cpu()  # [H,W]
                gt_b = get_mask_for_image(img_path, mvtec_root, IMG_SIZE)  # [H,W]

                # pixel-level
                all_scores_px.append(amap_b.view(-1))
                all_labels_px.append(gt_b.view(-1))

                # image-level: score = max anomaly, label = 1 if any defect pixel
                score_img = amap_b.max().item()
                label_img = int(gt_b.max().item() > 0.5)
                all_scores_img.append(score_img)
                all_labels_img.append(label_img)

                global_idx += 1

    scores_px = torch.cat(all_scores_px, dim=0).numpy()
    labels_px = torch.cat(all_labels_px, dim=0).numpy()

    scores_img = np.array(all_scores_img, dtype=np.float32)
    labels_img = np.array(all_labels_img, dtype=np.int64)

    # ----- Pixel-level AUROC -----
    if np.unique(labels_px).size == 1:
        print("Pixel labels are all the same; AUROC is undefined.")
    else:
        auroc_px = roc_auc_score(labels_px, scores_px)
        print(f"Pixel-level AUROC: {auroc_px:.4f}")

    # ----- Image-level AUROC -----
    if np.unique(labels_img).size == 1:
        print("Image labels are all the same; AUROC is undefined.")
    else:
        auroc_img = roc_auc_score(labels_img, scores_img)
        print(f"Image-level AUROC: {auroc_img:.4f}")


if __name__ == "__main__":
    main()
