
import torch
import torch.nn.functional as F
import os
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
from statistics import mean
from skimage import measure
from sklearn.metrics import auc


from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import torch.nn as nn

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class PlainImageDir(Dataset):
    """
    Dataset for a single directory containing only images (no class subfolders).
    Returns (image, 0) for every sample.
    """
    def __init__(self, root, transform=None):
        self.root = Path(root)
        self.transform = transform

        exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
        paths = []
        for ext in exts:
            paths.extend(self.root.glob(ext))
        self.paths = sorted(paths)

        if not self.paths:
            raise FileNotFoundError(f"No images found in {self.root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = 0  # all normal for train/stats
        return img, label


def build_loaders(
    mvtec_class_root: str,
    batch_train: int = 16,
    batch_stats: int = 16,
    batch_test: int = 1,
    img_size: int = 256,
    num_workers: int = 4,
):
    """
    Build DataLoaders for a single MVTec AD class.

    mvtec_class_root: path to e.g. ".../mvtec/metal_nut"
    """

    mvtec_class_root = Path(mvtec_class_root)

    train_dir = mvtec_class_root / "train" / "good"   # normals only
    test_dir  = mvtec_class_root / "test"             # good + defects

    if not train_dir.is_dir():
        raise FileNotFoundError(f"train_dir not found: {train_dir}")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"test_dir not found: {test_dir}")

    common_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # normal images only (flat directory)
    train_ds = PlainImageDir(root=train_dir, transform=common_tf)

    # same as train
    stats_ds = PlainImageDir(root=train_dir, transform=common_tf)

    # Test set: good + all anomaly subtypes
    # test/ has subfolders (good, screw, etc.), so ImageFolder works here.
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=common_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    stats_loader = DataLoader(
        stats_ds,
        batch_size=batch_stats,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_test,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, stats_loader, test_loader



@torch.no_grad()
def compute_teacher_stats(teacher, stats_loader, device="cuda"):
    """
    Compute per-channel μ/σ for each teacher feature map (L2, L3, L4).
    Returns:
        mu, sd: dict[layer_name] -> 1D tensor [C]
    """
    teacher.eval()

    sum_dict    = {}
    sumsq_dict  = {}
    count_dict  = {}

    for xb, _ in stats_loader:
        xb = xb.to(device, non_blocking=True)
        feats = teacher(xb) 

        for k, v in feats.items():
            # v: [B, C, H, W]
            B, C, H, W = v.shape
            v_flat = v.permute(1, 0, 2, 3).reshape(C, -1)  # [C, B*H*W]

            if k not in sum_dict:
                sum_dict[k]   = v_flat.sum(dim=1)
                sumsq_dict[k] = (v_flat ** 2).sum(dim=1)
                count_dict[k] = v_flat.shape[1]
            else:
                sum_dict[k]   += v_flat.sum(dim=1)
                sumsq_dict[k] += (v_flat ** 2).sum(dim=1)
                count_dict[k] += v_flat.shape[1]

    mu = {}
    sd = {}
    eps = 1e-6
    for k in sum_dict.keys():
        cnt = count_dict[k]
        mu_k = sum_dict[k] / cnt
        ex2  = sumsq_dict[k] / cnt
        var  = torch.clamp(ex2 - mu_k ** 2, min=0.0)
        sd_k = torch.sqrt(var + eps)
        mu[k] = mu_k
        sd[k] = sd_k

    return mu, sd



def compute_global_amap_stats(model, loader, mu_stats, sd_stats, device,
                              max_samples=2_000_000, per_image_samples=2048):
    """
    Approx dataset-level stats by sampling pixels from anomaly maps.
    max_samples caps total sampled pixels across the whole loader.
    """
    model.eval()
    model.encoder.eval() # doing this to be safe
    samples = []
    total = 0

    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device, non_blocking=True)

            teacher_feats, student_feats, _, _ = model(xb)
            amap = anomaly_map_from_feats(teacher_feats, student_feats, mu_stats, sd_stats)  # [B,1,H,W]
            amap = amap[:, 0]  # [B,H,W]

            B, H, W = amap.shape
            flat = amap.reshape(B, -1)

            # sample per image (uniform)
            k = min(per_image_samples, flat.shape[1])
            idx = torch.randint(0, flat.shape[1], (B, k), device=flat.device)
            picked = flat.gather(1, idx).reshape(-1).detach().cpu()

            samples.append(picked)
            total += picked.numel()
            if total >= max_samples:
                break

    vals = torch.cat(samples)
    if vals.numel() > max_samples:
        vals = vals[:max_samples]

    return {
        "max": vals.max().item(),
        "p99": torch.quantile(vals, 0.99).item(),
        "p995": torch.quantile(vals, 0.995).item(),
    }




def anomaly_map_from_feats(teacher_feats, student_feats, mu_stats, sd_stats, img_size=256):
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
        # sd_k = sd_stats[name].to(T.device)[None, :, None, None]
        sd_k = sd_stats[name].to(T.device)[None, :, None, None].clamp_min(1e-6)


        Tn = (T - mu_k) / sd_k
        Sn = (S - mu_k) / sd_k

        diff = (Sn - Tn) ** 2
        score = diff.mean(dim=1, keepdim=True)

        score_up = F.interpolate(
            score, size=(img_size, img_size), mode="bilinear", align_corners=False
        )
        amap_list.append(score_up)

    return torch.stack(amap_list, dim=0).mean(dim=0)


def rd4ad_loss(teacher_feats, student_feats, mu, sd,
               use_cosine: bool = False,
               cosine_weight: float = 0.5):
    """
    Classic RD4AD-style loss across L2/L3/L4 with whitening.

    teacher_feats: dict{"L2","L3","L4"} from Encoder
    student_feats: dict{"L2","L3","L4"} from Decoder
    mu, sd: dict[layer_name] -> [C] tensors

    NOTE: Essentially iterates through each layer, calculates the loss between the teacher and student classes and then returns the loss/num_layers
    """
    layers = ["L2", "L3", "L4"]
    loss_total = 0.0
    num_layers = len(layers)

    for name in layers:
        T = teacher_feats[name]
        S = student_feats[name]

        # Whiten
        mu_k = mu[name].to(T.device)[None, :, None, None]
        sd_k = sd[name].to(T.device)[None, :, None, None]

        Tn = (T - mu_k) / sd_k
        Sn = (S - mu_k) / sd_k

        # L2 reconstruction
        l2 = F.mse_loss(Sn, Tn)

        if not use_cosine:
            loss_total += l2
        else:
            # cosine over channels, averaged over spatial locations and batch
            # flatten spatial dims:
            B, C, H, W = Tn.shape
            T_flat = Tn.view(B, C, -1)  # [B, C, HW]
            S_flat = Sn.view(B, C, -1)

            # cosine per pixel, then average
            cos = F.cosine_similarity(S_flat, T_flat, dim=1)  # [B, HW]
            cos_loss = 1.0 - cos.mean()
            loss_total += (1.0 - cosine_weight) * l2 + cosine_weight * cos_loss

    return loss_total / num_layers



def pool_mu(mu):
    # global average pool over spatial dims
    return mu.mean(dim=[2, 3])   # (B, emb_dim)



class CenterLoss(nn.Module):
    """
    Center loss
    - this pulls each sample towards it's class's center
    """

    def __init__(self, num_classes, feat_dim, device):
        super(CenterLoss, self).__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.device = device

        # Initialize the class centers
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim).to(device))

    def forward(self, x, labels):
        """
        Args:
          x: feature matrix with shape (batch_size, feat_dim).
          labels: ground truth labels with shape (num_classes).
        """
        # Get the current batch centers
        current_centers = self.centers[labels]
        center_loss = torch.mean((x - current_centers) ** 2)

        return center_loss


class C_KL_Loss(nn.Module):
    """
    Joint loss function using KL divergence and center loss.

    The inter-class separation loss is a way to push classes away from each other.

    The idea here is that the combination of c_kl_loss and rd4ad loss will force a combination of the scalars so that the model will make predictions more in the direciton (very specificly using that word here because we're dealing with vectors) of what the loss was telling it. Still weird for me to think this sometimes because its kinda weird that the meaning doesn't collapse but i guess when its all just directional vectors, they won't collapse like that.
    """
    
    def __init__(self, lambda_kl, lambda_center, lambda_inter,
                 num_classes, feat_dim, device, margin=1.0):
        super().__init__()
        self.lambda_kl = lambda_kl
        self.lambda_center = lambda_center
        self.lambda_inter = lambda_inter
        self.num_classes = num_classes
        self.center_loss = CenterLoss(num_classes, feat_dim, device)
        self.margin = margin

    def forward(self, mu_pooled, logvar_pooled, labels):
        """
        mu_pooled:     (B, feat_dim)
        logvar_pooled: (B, feat_dim)
        labels:        (B,) environment IDs
        """
        # KL against N(0, I)
        kl_per_el = -0.5 * torch.sum(1 + logvar_pooled - mu_pooled.pow(2) - logvar_pooled.exp())
        kl_loss = kl_per_el.mean()

        # center loss per class
        c_loss = self.center_loss(mu_pooled, labels)

        # inter-class separation on centers
        centers = self.center_loss.centers  # (num_classes, feat_dim)
        inter_class_loss = 0.0
        num_pairs = 0
        
        for i in range(self.num_classes):
            for j in range(i + 1, self.num_classes):
                dist = torch.norm(centers[i] - centers[j], p=2)
                
                # safer margin version than 1/dist
                # if dist is small then margin is high and loss is high
                # if dist is larger than margin val, then loss equals zero
                inter_class_loss = inter_class_loss + F.relu(self.margin - dist) ** 2
                num_pairs += 1
                
        inter_class_loss = inter_class_loss / max(num_pairs, 1)

        # aggregate loss
        total_latent = (self.lambda_kl * kl_loss + self.lambda_center * c_loss + self.lambda_inter * inter_class_loss)
        return total_latent



def topk_zscore_score(amap_tensor, k_frac=0.01, eps=1e-6):
    """
    amap_tensor: [H,W] anomaly map (already aggregated over layers).
    k_frac: fraction of pixels to use for top-k (e.g. 0.01 = top 1%).
    Returns:
      img_score: scalar image-level score from top-k z-scores
      sparse_map: [H,W] tensor with only top-k z-scores (others = 0)
    """
    flat = amap_tensor.view(-1)

    # Per-image z-score
    mean = flat.mean()
    std = flat.std(unbiased=False)
    z = (flat - mean) / (std + eps)   # [N]

    # Determine k
    num_pixels = flat.numel()
    k = max(1, int(k_frac * num_pixels))

    # Top-k z-scores for image-level score
    topk_vals, _ = torch.topk(z, k)
    img_score = topk_vals.mean().item()

    # Sparse map for visualization: keep only top-k z-scores
    thresh = topk_vals.min()  # lowest value among the top-k
    z_map = z.view_as(amap_tensor)
    sparse_map = torch.where(z_map >= thresh, z_map, torch.zeros_like(z_map))

    return img_score, sparse_map


def compute_pro(masks: np.ndarray, amaps: np.ndarray, num_th: int = 200) -> float:
    """
    PRO-AUC with FPR normalized, restricted to FPR < 0.3 (RD4AD style).
    masks: (N,H,W) binary {0,1}
    amaps: (N,H,W) float anomaly maps
    """
    assert isinstance(amaps, np.ndarray) and isinstance(masks, np.ndarray)
    assert amaps.ndim == 3 and masks.ndim == 3
    assert amaps.shape == masks.shape

    df = pd.DataFrame([], columns=["pro", "fpr", "threshold"])
    binary_amaps = np.zeros_like(amaps, dtype=bool)

    min_th = amaps.min()
    max_th = amaps.max()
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
            [df, pd.DataFrame({"pro": [mean(pros) if len(pros) else 0.0], "fpr": [fpr], "threshold": [th]})],
            ignore_index=True,
        )

    df = df[df["fpr"] < 0.3]
    if len(df) < 2:
        return 0.0

    df["fpr"] = df["fpr"] / (df["fpr"].max() + 1e-12)
    return float(auc(df["fpr"], df["pro"]))


