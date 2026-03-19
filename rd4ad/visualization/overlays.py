import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import gaussian_filter

from ..data.transforms import IMAGENET_MEAN, IMAGENET_STD


def denormalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Convert normalized tensor [3,H,W] to float numpy [H,W,3] in [0,1]."""
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    img = img_tensor.clone().cpu() * std_t + mean_t
    img = torch.clamp(img, 0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def min_max_norm_np(x: np.ndarray, eps: float = 1e-12):
    a_min, a_max = x.min(), x.max()
    return (x - a_min) / (a_max - a_min + eps)


def cvt2heatmap(gray_u8: np.ndarray):
    return cv2.applyColorMap(gray_u8, cv2.COLORMAP_JET)


def show_cam_on_image(img_u8: np.ndarray, heatmap_u8: np.ndarray):
    """RD4AD overlay: cam = anomaly/255 + img/255, normalized."""
    cam = np.float32(heatmap_u8) / 255.0 + np.float32(img_u8) / 255.0
    cam = cam / (np.max(cam) + 1e-12)
    return np.uint8(255.0 * cam)


def tensor_to_u8_rgb(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Convert normalized torch image [3,H,W] to uint8 RGB [H,W,3]."""
    img_np = denormalize(img_tensor, mean, std)
    img_u8 = np.uint8(np.clip(img_np * 255.0, 0, 255))
    img_norm = min_max_norm_np(img_u8.astype(np.float32))
    return np.uint8(np.clip(img_norm * 255.0, 0, 255))


def save_overlay_rd4ad(img_tensor, anomaly_map_hw, save_path, sigma=4.0,
                       title_text=None):
    """
    RD4AD visualization: anomaly_map -> gaussian -> heatmap (JET inverted) -> overlay.

    Args:
        title_text: optional string to display as title on the image
                    (e.g. "Pred: bottle | Anomaly: YES | Score: 0.82")
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    img_rgb_u8 = tensor_to_u8_rgb(img_tensor)
    amap = anomaly_map_hw.detach().cpu().numpy().astype(np.float32)
    amap = gaussian_filter(amap, sigma=sigma)
    amap_norm = min_max_norm_np(amap)

    heat = np.uint8(np.clip(255.0 - amap_norm * 255.0, 0, 255))
    heatmap = cvt2heatmap(heat)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    cam = show_cam_on_image(img_rgb_u8, heatmap_rgb)

    plt.figure(figsize=(4, 4))
    plt.imshow(cam)
    if title_text:
        plt.title(title_text, fontsize=8, pad=4)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(str(save_path), bbox_inches="tight", pad_inches=0.1 if title_text else 0)
    plt.close()


def save_scale_overlay(img_tensor, amap_tensor, save_path, scale=None,
                       title_text=None):
    """Overlay with configurable global scale normalization."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    img_np = denormalize(img_tensor)
    amap = amap_tensor.cpu().numpy()

    if scale is None or scale <= 0:
        a_min, a_max = amap.min(), amap.max()
        amap_norm = (amap - a_min) / (a_max - a_min + 1e-12)
    else:
        amap_norm = np.clip(amap / (scale + 1e-12), 0.0, 1.0)

    plt.figure(figsize=(4, 4))
    plt.imshow(img_np)
    plt.imshow(-amap_norm, cmap="jet_r", alpha=0.5, interpolation="bilinear")
    if title_text:
        plt.title(title_text, fontsize=8, pad=4)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(str(save_path), bbox_inches="tight", pad_inches=0.1 if title_text else 0)
    plt.close()


def save_overlay(img_tensor, amap_tensor, save_path, title_text=None):
    """Simple per-image normalized overlay."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    img_np = denormalize(img_tensor)
    amap = amap_tensor.cpu().numpy()

    a_min, a_max = amap.min(), amap.max()
    amap_norm = (amap - a_min) / (a_max - a_min) if a_max > a_min else amap * 0.0

    plt.figure(figsize=(4, 4))
    plt.imshow(img_np)
    plt.imshow(amap_norm, cmap="jet", alpha=0.5, interpolation="bilinear")
    if title_text:
        plt.title(title_text, fontsize=8, pad=4)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(str(save_path), bbox_inches="tight", pad_inches=0.1 if title_text else 0)
    plt.close()
