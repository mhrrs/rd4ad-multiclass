import numpy as np
import pandas as pd
import torch
from statistics import mean
from pathlib import Path
from PIL import Image
from skimage import measure
from sklearn.metrics import auc


def topk_zscore_score(amap_tensor, k_frac=0.01, eps=1e-6):
    """
    Compute image-level anomaly score from top-k z-scores of the anomaly map.

    Args:
        amap_tensor: [H,W] anomaly map
        k_frac: fraction of pixels for top-k (e.g. 0.01 = top 1%)
    Returns:
        img_score: scalar
        sparse_map: [H,W] with only top-k z-scores (rest = 0)
    """
    flat = amap_tensor.view(-1)
    m = flat.mean()
    s = flat.std(unbiased=False)
    z = (flat - m) / (s + eps)

    k = max(1, int(k_frac * flat.numel()))
    topk_vals, _ = torch.topk(z, k)
    img_score = topk_vals.mean().item()

    thresh = topk_vals.min()
    z_map = z.view_as(amap_tensor)
    sparse_map = torch.where(z_map >= thresh, z_map, torch.zeros_like(z_map))

    return img_score, sparse_map


def compute_pro(masks: np.ndarray, amaps: np.ndarray, num_th: int = 200) -> float:
    """
    PRO-AUC with FPR normalized, restricted to FPR < 0.3 (RD4AD style).
    masks: (N,H,W) binary {0,1}
    amaps: (N,H,W) float anomaly maps
    """
    assert amaps.ndim == 3 and masks.ndim == 3
    assert amaps.shape == masks.shape

    df = pd.DataFrame([], columns=["pro", "fpr", "threshold"])
    binary_amaps = np.zeros_like(amaps, dtype=bool)

    min_th, max_th = amaps.min(), amaps.max()
    delta = (max_th - min_th) / num_th if max_th > min_th else 1.0

    for th in np.arange(min_th, max_th, delta):
        binary_amaps[...] = amaps > th

        pros = []
        for binary_amap, mask in zip(binary_amaps, masks):
            labeled = measure.label(mask)
            for region in measure.regionprops(labeled):
                coords = region.coords
                tp_pixels = binary_amap[coords[:, 0], coords[:, 1]].sum()
                pros.append(tp_pixels / region.area)

        inverse_masks = 1 - masks
        fp_pixels = np.logical_and(inverse_masks.astype(bool), binary_amaps).sum()
        fpr = fp_pixels / (inverse_masks.sum() + 1e-12)

        df = pd.concat(
            [df, pd.DataFrame({"pro": [mean(pros) if pros else 0.0], "fpr": [fpr], "threshold": [th]})],
            ignore_index=True,
        )

    df = df[df["fpr"] < 0.3]
    if len(df) < 2:
        return 0.0

    df["fpr"] = df["fpr"] / (df["fpr"].max() + 1e-12)
    return float(auc(df["fpr"], df["pro"]))


def get_mask_for_image(img_path: Path, mvtec_root: Path, img_size: int):
    """Load the ground truth mask for a test image. Returns [H,W] float tensor."""
    rel = img_path.relative_to(mvtec_root)
    parts = rel.parts
    defect_type = parts[1]

    if defect_type == "good":
        return torch.zeros(img_size, img_size)

    mask_name = img_path.stem + "_mask" + img_path.suffix
    mask_path = mvtec_root / "ground_truth" / defect_type / mask_name

    if not mask_path.is_file():
        return torch.zeros(img_size, img_size)

    m = Image.open(mask_path).convert("L")
    m = m.resize((img_size, img_size), resample=Image.NEAREST)
    m_bin = (np.array(m) > 0).astype(np.float32)
    return torch.from_numpy(m_bin)


def build_test_sample_meta(test_ds, class_roots):
    """Build a flat list of (img_path, mvtec_root, env_id) aligned with DataLoader order."""
    from torch.utils.data import ConcatDataset

    class_roots = [Path(r) for r in class_roots]
    sample_meta = []

    if isinstance(test_ds, ConcatDataset):
        if len(test_ds.datasets) != len(class_roots):
            raise ValueError(
                f"#sub-datasets ({len(test_ds.datasets)}) != #class_roots ({len(class_roots)})"
            )
        for env_id, (root, ds) in enumerate(zip(class_roots, test_ds.datasets)):
            for img_path, cls in ds.samples:
                sample_meta.append((Path(img_path), root, env_id))
    else:
        if len(class_roots) != 1:
            raise ValueError("Single test dataset but multiple class_roots provided.")
        root = class_roots[0]
        for img_path, cls in test_ds.samples:
            sample_meta.append((Path(img_path), root, 0))

    return sample_meta
