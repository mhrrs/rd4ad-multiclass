import cv2
from scipy.ndimage import gaussian_filter
import numpy as np
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset
from PIL import Image
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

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

# add some naming iteration here so that you don't overwrite old data
OUT_DIR     = "results/rd4ad_mce_v3/eval_overlays/"
MAX_OVERLAY_IMAGES = 20
IMG_SIZE   = 256
BATCH_TEST = 1
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
# =====================

def min_max_norm_np(x: np.ndarray, eps: float = 1e-12):
    a_min, a_max = x.min(), x.max()
    return (x - a_min) / (a_max - a_min + eps)

def cvt2heatmap(gray_u8: np.ndarray):
    # gray_u8 expected uint8 [H,W]
    return cv2.applyColorMap(gray_u8, cv2.COLORMAP_JET)

def show_cam_on_image(img_u8: np.ndarray, heatmap_u8: np.ndarray):
    """
    RD4AD behavior:
      cam = anomaly_map/255 + img/255
      cam = cam / max(cam)
      return uint8(255*cam)
    Both inputs are uint8 [H,W,3].
    """
    cam = np.float32(heatmap_u8) / 255.0 + np.float32(img_u8) / 255.0
    cam = cam / (np.max(cam) + 1e-12)
    return np.uint8(255.0 * cam)

def tensor_to_u8_rgb(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """
    Convert normalized torch image [3,H,W] to uint8 RGB [H,W,3],
    then min-max norm like RD4AD does for visualization.
    """
    img_np = denormalize(img_tensor, mean, std)  # float [H,W,3] in [0,1]
    img_u8 = np.uint8(np.clip(img_np * 255.0, 0, 255))

    # RD4AD does min_max_norm(img)*255 after converting to numpy*255
    img_norm = min_max_norm_np(img_u8.astype(np.float32))
    img_u8 = np.uint8(np.clip(img_norm * 255.0, 0, 255))
    return img_u8  # RGB uint8

def save_overlay_rd4ad(img_tensor, anomaly_map_hw: torch.Tensor, save_path: Path, sigma: float = 4.0):
    """
    Strict RD4AD visualization pipeline:
      anomaly_map -> gaussian_filter -> min_max_norm -> heatmap (JET, with inversion) ->
      min_max_norm(image) -> overlay -> save
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # image to uint8 RGB (and min-max norm like RD4AD)
    img_rgb_u8 = tensor_to_u8_rgb(img_tensor)  # [H,W,3] RGB uint8

    # turn the anomaly map to numpy
    amap = anomaly_map_hw.detach().cpu().numpy().astype(np.float32)  # [H,W]

    # gaussian filter
    amap = gaussian_filter(amap, sigma=sigma)

    # min-max norm (0..1)
    amap_norm = min_max_norm_np(amap)

    # RD4AD: cvt2heatmap(255 - ano_map*255)
    heat = np.uint8(np.clip(255.0 - amap_norm * 255.0, 0, 255))
    heatmap = cvt2heatmap(heat)  # BGR uint8

    # RD4AD converts img using cv2 COLOR_BGR2RGB because their img is BGR.
    # Our img_rgb_u8 is already RGB, but show_cam_on_image expects same channel order for both
    # Convert heatmap to RGB for consistent overlay
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # overlay
    cam = show_cam_on_image(img_rgb_u8, heatmap_rgb)

    # save with matplotlib (keeps RGB)
    plt.figure(figsize=(4, 4))
    plt.imshow(cam)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(str(save_path), bbox_inches="tight", pad_inches=0)
    plt.close()


def save_scale_overlay(img_tensor, amap_tensor, save_path, scale):
    img_np = denormalize(img_tensor)
    amap = amap_tensor.cpu().numpy()

    if scale is None or scale <= 0:
        return
        # fallback to per-image normalization
        a_min, a_max = amap.min(), amap.max()
        amap_norm = (amap - a_min) / (a_max - a_min + 1e-12)
    else:
        amap_norm = np.clip(amap / scale+1e-12, 0.0, 1.0)

    plt.figure(figsize=(4, 4))
    plt.imshow(img_np)
    plt.imshow(-amap_norm, cmap="jet_r", alpha=0.5, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(str(save_path), bbox_inches="tight", pad_inches=0)
    plt.close()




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
