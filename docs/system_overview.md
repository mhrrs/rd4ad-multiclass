# RD4AD Multi-Class: Complete System Overview

## 1. What This Project Does

This project implements and extends **Reverse Distillation for Anomaly Detection (RD4AD)** — a teacher-student architecture for detecting manufacturing defects in images. The original paper trains one model per product class. Our extension (**MCE — Multi-Class Embedding**) trains a **single model** across multiple product classes simultaneously, using a VAE-style latent space with class-aware losses to separate different product representations while maintaining anomaly detection quality.

**The system can**:
- Detect pixel-level anomalies (scratches, dents, stains) in manufacturing images
- Classify which product class an image belongs to (metal_nut, bottle, cable, etc.)
- Do both with a single model instead of loading N separate models

---

## 2. Architecture

### 2.1 Core RD4AD Pipeline

```
Input Image (256×256×3)
    │
    ▼
┌──────────────────┐
│  Encoder (FROZEN) │  wide_resnet50_2, ImageNet pretrained
│  Teacher network   │  Extracts intermediate features:
│                    │    L1: 256ch (64×64)
│                    │    L2: 512ch (32×32)
│                    │    L3: 1024ch (16×16)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│    Bottleneck     │  Information bottleneck — this is the key
│    (TRAINABLE)    │  component. Normal patterns compress well;
│                    │  anomalous patterns don't.
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Decoder          │  Reverse ResNet — reconstructs encoder features
│  Student network  │  from the compressed bottleneck output.
│  (TRAINABLE)      │    L3: 1024ch → L2: 512ch → L1: 256ch
└────────┬─────────┘
         │
         ▼
  Compare teacher vs student features
  at each layer → anomaly map
```

**How anomaly detection works**: The model is trained ONLY on normal images. The bottleneck learns to compress and reconstruct normal feature patterns. At test time, if an image has a defect, the bottleneck can't represent it → the decoder reconstructs something different from what the teacher produced → high cosine distance at the defect location → anomaly detected.

### 2.2 Bottleneck Variants

| Variant | Config key | Architecture | Use case |
|---|---|---|---|
| **Official BNLayer** | `"official"` | Multi-scale fusion + 3 ResNet Bottleneck blocks + BatchNorm → 2048ch | Single-class anomaly detection (matches paper) |
| **LatentBNLayer** | `"latent_official"` | BNLayer + mu/logvar conv1x1 heads + reparameterization trick | Multi-class: adds VAE for latent space class separation |
| **OCBE** | `"oce"` | Simple MFF + conv alignment + GroupNorm → emb_dim | Legacy custom variant |
| **LatentOCBE** | `"latent"` | OCBE + mu/logvar heads + reparameterization | Legacy custom multi-class variant |

The `latent_official` variant is our primary model. It wraps the official BNLayer (proven architecture) and adds only the minimal VAE extension needed for multi-class.

### 2.3 LatentBNLayer Detail

```
Encoder features {L1: 256ch, L2: 512ch, L3: 1024ch}
    │
    ▼
┌──────────────────────────────────────┐
│  BNLayer (Official RD4AD Bottleneck) │
│                                      │
│  L1 → conv3x3(s2) → BN → ReLU      │
│     → conv3x3(s2) → BN → ReLU  ────→ 1024ch
│  L2 → conv3x3(s2) → BN → ReLU  ────→ 1024ch
│  L3 → pass-through             ────→ 1024ch
│                                      │
│  Concatenate → 3072ch                │
│  → 3× ResNet Bottleneck blocks       │
│  → 2048ch output (8×8 spatial)       │
└────────┬─────────────────────────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
 mu_head   logvar_head      (conv1x1: 2048 → emb_dim)
    │         │
    │    logvar clamped to [-10, 2]
    │         │
    │    std = exp(0.5 * logvar)
    │         │
    └────┬────┘
         │
    z = mu + std * ε    (ε ~ N(0,I))
         │
         ▼
    Decoder input (2048ch)
```

**Key stability measures**:
- `logvar_head` weights initialized to zeros → std ≈ 1 at training start
- `logvar` clamped to [-10, 2] → prevents exp() overflow

---

## 3. Loss Functions

### 3.1 Reconstruction Loss (Cosine Similarity)

```python
L_rd = Σ_layer mean(1 - cos_sim(teacher[layer].flatten, student[layer].flatten))
```

Pure angular distance between teacher and student feature vectors per layer. Direction-only (magnitude-invariant), which is ideal for anomaly detection: defects change the direction of feature vectors, not necessarily their magnitude.

### 3.2 Latent Loss (C_KL_Loss) — Only for multi-class variants

Three components, all dimension-normalized:

**KL Divergence** — Regularizes the latent distribution toward N(0,I):
```python
kl_loss = mean(-0.5 * (1 + logvar - mu² - exp(logvar)))  # mean over BOTH batch and dims
```

**Center Loss** — Pulls each sample toward its class center:
```python
center_loss = mean((mu_pooled - centers[labels])²)
```
Centers are learnable parameters (nn.Parameter), initialized near zero with `randn * 0.01`.

**Inter-Class Margin Loss** — Pushes class centers apart:
```python
for each pair (i, j):
    dist_sq = mean((centers[i] - centers[j])²)   # per-dimension, not L2 norm
    inter_loss += ReLU(margin - dist_sq)
inter_loss /= num_pairs
```

**Total loss**:
```python
L_total = L_rd + lambda_latent * (lambda_kl * kl + lambda_center * center + lambda_inter * inter)
```

### 3.3 Why dimension normalization matters

All latent loss components use element-wise mean (not sum). This makes the lambda values behave consistently regardless of `feat_dim` (256 vs 512 vs 2048). Without this, switching from emb_dim=512 to emb_dim=2048 would multiply the KL loss by 4×, causing training instability.

---

## 4. Data Pipeline

### 4.1 MVTec AD Dataset

Standard manufacturing anomaly detection benchmark. Each class has:
```
metal_nut/
  train/
    good/          ← ~220 normal images
  test/
    good/          ← normal test images
    bent/          ← anomaly type 1 (with masks)
    color/         ← anomaly type 2
    flip/          ← ...
    scratch/
  ground_truth/    ← pixel-level anomaly masks
```

### 4.2 Multi-Class Loading

`PlainImageDir` loads training images from `{class_root}/train/good/` and assigns each class an `env_label` (integer ID: 0=metal_nut, 1=bottle, 2=cable).

For multi-class, `ConcatDataset` merges multiple class datasets. The DataLoader shuffles across all classes, and each batch contains a mix of product types. The `env_label` is used by the center loss to pull samples toward the correct class center.

Test data uses `ImageFolder` which preserves the `good/bent/scratch/...` subfolder structure for evaluation.

### 4.3 Transforms

All images: `Resize(img_size) → ToTensor → Normalize(ImageNet mean/std)`

No data augmentation — the teacher features should be deterministic for consistent reconstruction targets.

---

## 5. Training

### 5.1 Optimizer Settings (Official)

| Parameter | Value | Why |
|---|---|---|
| Optimizer | Adam | Standard adaptive optimizer |
| Learning rate | 0.005 | Higher than typical (0.001) for fast convergence |
| beta1 | 0.5 | Low momentum — makes optimizer more responsive to per-batch gradients |
| beta2 | 0.999 | Standard second moment |
| Weight decay | 0 | No regularization — we WANT to fully fit normal data |
| Scheduler | None | Constant LR for 200 epochs |

### 5.2 Training Loop

1. Encoder runs in eval mode (frozen, BatchNorm uses running stats)
2. Bottleneck + decoder train normally
3. For latent variants: `mu_pooled = mu.mean(dim=[2,3])` — spatial average to get per-image embedding
4. Mixed precision (AMP) with GradScaler when on CUDA
5. Center loss parameters are in a separate param group (no weight decay)

### 5.3 Current Training Runs

**Official Baseline** (completed):
- Config: `configs/rd4ad_official.yaml`
- Bottleneck: `official` (deterministic BNLayer)
- Data: metal_nut only (single class)
- Results: Pixel AUROC 0.9727, Image AUROC 0.9677, PRO 0.9361
- Final reconstruction loss: 0.067

**MCE Multi-Class** (in progress):
- Config: `configs/mce_multi_class.yaml`
- Bottleneck: `latent_official` (LatentBNLayer — VAE on official arch)
- Data: metal_nut + bottle + cable (3 classes)
- Loss lambdas: latent=0.1, center=0.5, kl=0.01, inter=1.0, margin=1.0
- At epoch ~117: rd_loss=0.132, latent_loss=0.011 (no NaN, stable)

---

## 6. Evaluation

### 6.1 Anomaly Map

**Cosine mode** (official, used for all current models):
```python
anomaly_map = Σ_layer interpolate(1 - cosine_similarity(teacher, student), img_size)
anomaly_map = gaussian_filter(anomaly_map, sigma=4)
```

Each pixel gets a score based on angular difference between teacher and student feature vectors at that spatial location. Gaussian smoothing reduces per-pixel jitter.

### 6.2 Image-Level Score

`max(anomaly_map)` — the hottest pixel determines if the image is anomalous. Works because the cosine anomaly map is well-calibrated (normal images have uniformly low values).

### 6.3 Metrics

- **Pixel AUROC**: How well each pixel is classified as normal/anomalous
- **Image AUROC**: How well each image is classified as normal/anomalous
- **PRO-AUC**: Per-Region Overlap — measures segmentation quality per connected anomaly component (more strict than pixel AUROC)
- **Classification Accuracy**: For multi-class models, how often the nearest-center prediction matches the true product class

### 6.4 Classification (Multi-Class Only)

The `LatentClassifier` uses the learned center vectors from `C_KL_Loss`:
1. Forward pass → get `mu_pooled` (spatial average of mu head output)
2. Compute L2 distance to each class center
3. Predict = argmin(distance)
4. Confidence = softmax(-distances)

---

## 7. Project Structure

```
rd4ad-multiclass/
├── configs/
│   ├── base.yaml                 # Custom variant defaults (resnet50, LatentOCBE)
│   ├── rd4ad_official.yaml       # Official RD4AD (single-class baseline)
│   ├── mce_multi_class.yaml      # MCE 3-class (LatentBNLayer on official arch)
│   ├── mce_single_class.yaml     # MCE single-class (latent bottleneck)
│   ├── mce_small.yaml            # Smaller MCE variant (emb_dim=256)
│   ├── rd4ad_baseline.yaml       # Custom OCE baseline
│   └── sweeps/
│       └── mce_latent_weights.yaml  # Autoresearch sweep definition
│
├── rd4ad/                        # Python package
│   ├── models/
│   │   ├── encoder.py            # Frozen backbone (wide_resnet50_2 / resnet50)
│   │   ├── official_bn.py        # BNLayer + LatentBNLayer (official bottleneck)
│   │   ├── official_decoder.py   # Reverse ResNet decoder (official)
│   │   ├── bottleneck.py         # OCE, OCBE, LatentOCE, LatentOCBE (custom)
│   │   ├── decoder.py            # Custom GroupNorm decoder
│   │   ├── blocks.py             # ConvGNReLU, ResBlockGN, DecodeBlock
│   │   └── rd4ad.py              # RD4AD wrapper + build_rd4ad() factory
│   │
│   ├── losses/
│   │   ├── rd4ad_loss.py         # cosine_loss() + rd4ad_loss() (whitened MSE)
│   │   └── center_loss.py        # CenterLoss + C_KL_Loss (KL + center + inter)
│   │
│   ├── data/
│   │   ├── datasets.py           # PlainImageDir (with env_label)
│   │   ├── loaders.py            # build_loaders() (single or multi-class)
│   │   └── transforms.py         # ImageNet normalization + resize
│   │
│   ├── evaluation/
│   │   ├── anomaly_map.py        # cosine_anomaly_map() + whitened MSE variant
│   │   ├── metrics.py            # compute_pro(), topk_zscore_score(), mask loading
│   │   ├── teacher_stats.py      # compute_teacher_stats() per-channel mu/sd
│   │   └── classifier.py         # LatentClassifier (nearest-center classification)
│   │
│   ├── visualization/
│   │   ├── overlays.py           # Anomaly map overlay rendering
│   │   ├── latent_viz.py         # t-SNE/PCA latent space visualization
│   │   ├── training_curves.py    # Loss component plots from train_log.json
│   │   └── center_tracking.py    # Center distance evolution across checkpoints
│   │
│   └── utils/
│       ├── config.py             # YAML loading + base inheritance + CLI overrides
│       └── checkpoint.py         # Save/load standardized checkpoints
│
├── scripts/
│   ├── train.py                  # Unified training (all variants via config)
│   ├── evaluate.py               # Full evaluation (AUROC, PRO, classification, overlays)
│   ├── record_results.py         # Structured JSON results recording
│   ├── classify.py               # Single-image/directory classification
│   ├── run_sweep.py              # Autoresearch-compatible objective script
│   └── visualize_latent.py       # Latent space visualization
│
├── program.md                    # Autoresearch instructions for LLM agent
├── docs/
│   ├── official_vs_ours.md       # Detailed architecture comparison
│   └── system_overview.md        # This file
│
├── models/                       # Legacy model folders (pre-refactor, frozen reference)
│   ├── rd4ad/
│   ├── rd4ad_mce_multi_class/
│   ├── rd4ad_mce_single_/
│   └── rd4ad_mce_single_class/
│
└── results/                      # Training outputs (checkpoints, logs, overlays)
```

---

## 8. Config System

YAML configs with base inheritance (`_base_: "base.yaml"`) and CLI overrides (`--training.lr=0.01`).

`num_classes` is auto-derived from `len(data.mvtec_roots)`.

Key config fields:
```yaml
model:
  bottleneck_type: "latent_official"  # selects architecture variant
  encoder_arch: "wide_resnet50_2"     # backbone
  emb_dim: 2048                       # latent dimension

training:
  loss_type: "cosine"                 # reconstruction loss type
  optimizer: "adam"                    # optimizer type
  adam_betas: [0.5, 0.999]            # low momentum for KD
  scheduler: "none"                   # no LR schedule

loss:
  lambda_latent: 0.1                  # overall latent weight
  lambda_center: 0.5                  # center pull strength
  lambda_kl: 0.01                     # KL regularization
  lambda_inter: 1.0                   # inter-class push
  margin: 1.0                         # separation margin

eval:
  anomaly_map_mode: "cosine"          # official anomaly map
  image_score_mode: "max"             # official scoring
  gaussian_sigma: 4                   # smoothing
```

---

## 9. Autoresearch Integration

### 9.1 How it works

`scripts/run_sweep.py` is a self-contained objective script that:
1. Accepts config + CLI overrides
2. Trains for a short budget (50 epochs)
3. Evaluates image and pixel AUROC
4. Prints `METRIC image_auroc=X.XXXXXX` to stdout

This is compatible with Karpathy's autoresearch framework where an LLM agent:
1. Reads `program.md` to understand the problem
2. Proposes hyperparameter configurations
3. Runs `run_sweep.py` with those params
4. Reads the metric output
5. Iterates ~12 experiments/hour

### 9.2 Parameters to tune

| Parameter | Range | Impact |
|---|---|---|
| `loss.lambda_latent` | [0.001, 1.0] | Overall reconstruction vs latent tradeoff |
| `loss.lambda_center` | [0.01, 5.0] | Intra-class compactness |
| `loss.lambda_kl` | [0.001, 0.5] | Regularization strength |
| `loss.lambda_inter` | [0.1, 10.0] | Inter-class separation |
| `loss.margin` | [0.1, 5.0] | Minimum center distance |
| `training.lr` | [0.001, 0.01] | Learning rate |

### 9.3 Results Recording

`scripts/record_results.py` runs full evaluation and saves structured JSON:
```json
{
  "experiment": "mce_multi_3class",
  "overall": {"pixel_auroc": 0.95, "image_auroc": 0.93, "pro_auc": 0.88},
  "per_class": {
    "metal_nut": {"pixel_auroc": 0.96, "image_auroc": 0.95, "pro_auc": 0.90},
    "bottle": {"pixel_auroc": 0.94, "image_auroc": 0.92, "pro_auc": 0.87},
    "cable": {"pixel_auroc": 0.93, "image_auroc": 0.91, "pro_auc": 0.85}
  },
  "classification": {"accuracy": 0.98},
  "config": { ... }
}
```

---

## 10. Deployment

Development happens on Mac, training on Jarvis Labs GPU instance. Sync via:
```bash
tar czf /tmp/sync.tar.gz --exclude='.git' --exclude='results' --exclude='__pycache__' --exclude='*.pt' .
scp /tmp/sync.tar.gz jarvis:/tmp/
ssh jarvis 'cd /home/rd4ad_multi && tar xzf /tmp/sync.tar.gz'
```

Training: `ssh jarvis 'cd /home/rd4ad_multi && nohup python scripts/train.py --config CONFIG > train.log 2>&1 &'`

Results pull: `scp jarvis:/home/rd4ad_multi/results/EXPERIMENT/* results/EXPERIMENT/`

---

## 11. Known Issues and Design Decisions

1. **VAE noise degrades reconstruction**: The reparameterization trick adds noise to the bottleneck, making reconstruction harder. This is the fundamental tradeoff — better latent structure costs some reconstruction quality. The MCE model's rd_loss converges ~2× higher than baseline.

2. **logvar initialization**: The logvar head must be zero-initialized. Random init causes exp(logvar) overflow → NaN in the first epoch. Clamping logvar to [-10, 2] provides additional safety.

3. **Dimension-normalized losses**: All latent loss components use element-wise mean, not sum-then-mean. This was a critical fix — with emb_dim=2048, sum-based KL was ~2048× too large, causing immediate NaN.

4. **Center initialization**: Centers are initialized with `randn * 0.01` (near origin), not `randn`. Large initial centers create huge initial inter-class distances that overwhelm the margin loss.

5. **Teacher stats are computed even for cosine loss**: The official cosine loss doesn't need teacher statistics, but we compute them anyway for checkpoint compatibility (evaluation scripts may use them for alternative anomaly map modes).

6. **BatchNorm train/eval asymmetry**: The encoder runs in eval mode during training (frozen), while the bottleneck and decoder train normally. BatchNorm in the bottleneck/decoder uses batch statistics during training and running averages during eval — this calibrates the model's behavior to the normal data distribution.
