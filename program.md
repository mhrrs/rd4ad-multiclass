# RD4AD Multi-Class Hyperparameter Optimization

## Goal
Maximize **image-level AUROC** for a multi-class anomaly detection model that handles 3 MVTec AD product classes (metal_nut, bottle, cable) simultaneously using a single model.

## Architecture
This is a **Reverse Distillation for Anomaly Detection (RD4AD)** model extended for multi-class:
- **Encoder**: Frozen `wide_resnet50_2` pretrained on ImageNet (teacher)
- **Bottleneck**: `LatentBNLayer` — the official RD4AD BNLayer (BatchNorm + 3 ResNet Bottleneck blocks fusing L1/L2/L3 features to 2048ch) with VAE-style mu/logvar heads and reparameterization
- **Decoder**: Official reverse ResNet decoder (mirror of encoder) — this is the student
- **Loss**: Cosine similarity reconstruction loss + latent space loss (KL + center loss + inter-class margin)

The key innovation is the **LatentBNLayer**: by adding a VAE bottleneck to the official architecture, we can learn class-specific latent representations. A **center loss** pulls each class's embeddings toward a learned center, **KL divergence** regularizes toward N(0,I), and an **inter-class margin loss** pushes class centers apart.

## What to tune
The critical hyperparameters are the **latent loss weights** — these control the balance between reconstruction quality (anomaly detection) and latent space structure (multi-class separation):

| Parameter | Config key | Current value | Range | Description |
|---|---|---|---|---|
| Lambda latent | `loss.lambda_latent` | 0.1 | [0.001, 1.0] | Overall weight of latent loss vs reconstruction loss |
| Lambda center | `loss.lambda_center` | 0.5 | [0.01, 5.0] | Weight of center loss (intra-class compactness) |
| Lambda KL | `loss.lambda_kl` | 0.01 | [0.001, 0.5] | Weight of KL divergence (regularization toward N(0,I)) |
| Lambda inter | `loss.lambda_inter` | 1.0 | [0.1, 10.0] | Weight of inter-class margin loss (class separation) |
| Margin | `loss.margin` | 1.0 | [0.1, 5.0] | Margin threshold for inter-class separation |
| Learning rate | `training.lr` | 0.005 | [0.001, 0.01] | Adam learning rate |

**Do NOT change**: `model.bottleneck_type`, `model.encoder_arch`, `model.emb_dim`, `training.optimizer`, `training.adam_betas`, `training.scheduler`, `training.loss_type`, or data paths. These are fixed to match the official RD4AD architecture.

## How to run an experiment

```bash
python scripts/run_sweep.py \
    --config configs/mce_multi_class.yaml \
    --training.epochs=50 \
    --loss.lambda_latent=0.1 \
    --loss.lambda_center=0.5 \
    --loss.lambda_kl=0.01 \
    --loss.lambda_inter=1.0 \
    --loss.margin=1.0
```

The script will:
1. Train for the specified epochs (use 50 for fast iteration)
2. Evaluate image-level and pixel-level AUROC
3. Print `METRIC image_auroc=X.XXXXXX` to stdout (this is your optimization target)
4. Also prints `METRIC pixel_auroc=X.XXXXXX` and `METRIC combined=X.XXXXXX`

## Key constraints
- Use **50 epochs** for sweep experiments (full training is 200 epochs)
- The reconstruction loss uses **pure cosine similarity** (official RD4AD) — do not change this
- The optimizer is **Adam(lr, betas=(0.5, 0.999))** with **no scheduler** — do not change this
- All latent loss components are **dimension-normalized** (mean over both batch and feature dims), so lambda values should be stable regardless of feat_dim

## What to watch out for
- If `lambda_latent` is too high, reconstruction quality degrades and anomaly detection suffers
- If `lambda_kl` is too high, the latent space collapses to N(0,I) and class centers can't separate
- If `lambda_center` is too high without enough `lambda_inter`, all classes collapse to the same center
- If `margin` is too high, the inter-class loss never satisfies and wastes optimization effort
- NaN loss means the latent loss is exploding — reduce lambda values

## Baseline reference
- Official single-class RD4AD (no VAE): Image AUROC ~0.97, Pixel AUROC ~0.97 (on metal_nut alone)
- Current MCE multi-class with default params: training in progress, expected lower but should be >0.90 if tuned well

## Metric to optimize
**Primary**: `image_auroc` (higher is better, range 0-1)
**Secondary**: `pixel_auroc` (higher is better)
