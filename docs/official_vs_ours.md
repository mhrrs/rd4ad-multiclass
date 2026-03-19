# Official RD4AD vs Our Implementation — Differences & Why They Matter

Comparison based on the official repo (`github.com/hq-deng/RD4AD`) cloned to `../rd4ad-official/`.

Our codebase now supports **both** architectures via config:
- `bottleneck_type: "official"` — matches the paper exactly
- `bottleneck_type: "oce"` or `"latent"` — our custom variants for multi-class

---

## 1. Encoder Backbone

| | Official | Ours (was) |
|---|---|---|
| **Architecture** | `wide_resnet50_2` | `resnet50` |
| **Pretrained weights** | `IMAGENET1K_V1` (older) | `IMAGENET1K_V2` (newer) |
| **Output layers** | L1 (256ch), L2 (512ch), L3 (1024ch) | L2 (512ch), L3 (1024ch), L4 (2048ch) |

### Why this matters

**wide_resnet50_2** has 2x wider internal bottleneck channels (128 vs 64 per block). While the output channel dimensions per layer are the same (256, 512, 1024, 2048), the wider internal representations allow each block to learn richer transformations. This gives the teacher encoder fundamentally more expressive intermediate features for the student to reconstruct.

**Different layers returned**: The official returns layers 1–3, skipping layer 4. Our code returned layers 2–4. This means the features being compared occupy different semantic levels:
- L1 captures low-level textures and edges (small receptive field)
- L4 captures high-level semantic patterns (large receptive field)

Using L1-L3 means anomaly detection focuses on texture/appearance reconstruction rather than high-level semantic reconstruction. For manufacturing defect detection (scratches, dents, stains), texture-level features are more discriminative than semantic features — a scratch changes local texture but not the overall "identity" of the object.

**Weight version**: V1 vs V2 pretrained weights were trained with different recipes (V2 uses modern training: longer schedule, mixup, cutmix, random erasing). The features have different statistical properties, which affects downstream loss calibration.

---

## 2. Bottleneck (the biggest difference)

### Official: `BNLayer` (BatchNorm + ResNet blocks)

```
L1 (256ch) → conv3x3(s2) → BN → ReLU → conv3x3(s2) → BN → ReLU → 1024ch
L2 (512ch) → conv3x3(s2) → BN → ReLU → 1024ch
L3 (1024ch) → pass-through → 1024ch
Concatenate → 3072ch → 3× ResNet Bottleneck blocks → 2048ch output
```

### Ours: `OCBE` (GroupNorm + simple convolutions)

```
L2, L3, L4 → 1×1 conv alignment to mff_ch → concatenate → 3×mff_ch
→ Conv-GN-ReLU → ResBlockGN → 1×1 conv → emb_dim output
```

### Why this matters

**Depth and capacity**: The official BNLayer has 3 full ResNet Bottleneck blocks (each with 3 conv layers = 9 conv layers total), plus the spatial alignment convs. Our OCBE has ~4 conv layers total. The official bottleneck is approximately **3x deeper**.

A deeper bottleneck creates a stronger information bottleneck. The key insight of reverse distillation is: the bottleneck must be tight enough that normal patterns can be faithfully compressed and reconstructed, but anomalous patterns cannot. Too shallow = everything passes through and anomalies are reconstructed well (low AUROC). Too deep = nothing passes through and even normal patterns are poorly reconstructed (noisy anomaly maps). The official's 3-block ResNet bottleneck hits a better sweet spot.

**BatchNorm vs GroupNorm**: BatchNorm computes statistics across the batch during training, which introduces an implicit regularization effect — each sample's representation is affected by what else is in the batch. This creates a form of "normalization coupling" that helps the bottleneck learn a more compact representation of normal data. GroupNorm is batch-independent, which is more stable for small batches but loses this regularization.

More importantly: BatchNorm behaves **differently in train vs eval mode**. During training, it normalizes using batch statistics. During eval, it uses running averages computed over the entire training set. This means the bottleneck's behavior at test time is calibrated to the training distribution's statistics — anomalous inputs that shift these statistics get distorted more, amplifying the anomaly signal.

**Spatial alignment**: The official explicitly downsamples L1 and L2 to match L3's spatial resolution using strided convolutions (learnable downsampling). Our code uses adaptive_avg_pool2d (fixed, non-learnable). Learnable alignment can discover which spatial frequencies to preserve vs discard for optimal anomaly detection.

---

## 3. Decoder

| | Official | Ours |
|---|---|---|
| **Architecture** | Reverse ResNet (deconv2x2 for upsampling) | Custom DecodeBlock (ConvTranspose2d + ConvGNReLU) |
| **Normalization** | BatchNorm | GroupNorm |
| **Depth** | 3 layers × (3+4+6) = 13 Bottleneck blocks | 3 DecodeBlocks × 2 convolutions |
| **Output** | {L1: 256ch, L2: 512ch, L3: 1024ch} | {L2: 512ch, L3: 1024ch, L4: 2048ch} |

### Why this matters

The official decoder is a **true mirror of the encoder**: same ResNet block structure, same layer counts (3,4,6 blocks per stage), just with transposed convolutions for upsampling. This symmetry matters because:

1. **Capacity matching**: The decoder has roughly the same capacity as the encoder's learnable blocks. This means it CAN perfectly reconstruct normal features (capacity isn't the bottleneck — the BNLayer is).

2. **The bottleneck does the filtering**: With a high-capacity decoder, anomaly detection sensitivity comes entirely from the BNLayer's information bottleneck. Our shallow decoder adds an additional uncontrolled bottleneck — it may fail to reconstruct even normal features perfectly, adding noise to the anomaly map.

3. **BatchNorm in decoder**: Same train/eval behavior difference applies. The decoder learns to produce features that match the encoder's statistical properties when the input is normal.

---

## 4. Loss Function

### Official: Pure Cosine Similarity

```python
loss = sum(mean(1 - cos_sim(teacher[i].flatten, student[i].flatten)))
```

### Ours: Whitened MSE + Optional Cosine

```python
Tn = (T - mu) / sd  # whitened teacher
Sn = (S - mu) / sd  # whitened student
loss = MSE(Sn, Tn) + cosine_weight * (1 - cos_sim(Sn, Tn))
```

### Why this matters

**Cosine similarity measures direction, not magnitude**. Two feature vectors can have very different magnitudes but identical cosine similarity if they point in the same direction. This is ideal for anomaly detection because:

- Normal reconstruction: student features should point in the same direction as teacher features → cosine sim ≈ 1 → loss ≈ 0
- Anomalous reconstruction: the bottleneck distorts the representation → student features point in a different direction → cosine sim < 1 → loss > 0

MSE measures absolute magnitude differences. This creates a problem: features from different spatial locations have wildly different magnitudes (activations in feature maps are not uniform). MSE loss gets dominated by high-magnitude spatial locations, making it insensitive to subtle anomalies in low-activation regions.

**Feature whitening changes the optimization landscape**. By normalizing teacher features to zero mean and unit variance, whitening compresses the dynamic range. This sounds helpful but actually removes information about the natural scale of features. Cosine similarity inherently handles scale differences without this preprocessing step.

**No whitening = no dependency on training statistics at loss time**. The official loss is computed directly on raw features. No precomputed mu/sd required, no risk of mu/sd estimation error affecting training.

---

## 5. Anomaly Map

### Official: Cosine Distance + Gaussian Smoothing

```python
anomaly_map = sum(1 - cosine_similarity(student[i], teacher[i]))  # per pixel
anomaly_map = gaussian_filter(anomaly_map, sigma=4)
```

### Ours: Whitened MSE (no smoothing)

```python
diff = ((teacher_whitened - student_whitened) ** 2).mean(dim=channels)
anomaly_map = mean_across_layers(interpolate(diff))
```

### Why this matters

**Cosine distance per pixel** computes the angular difference between the C-dimensional feature vectors at each spatial location. This produces spatially coherent anomaly maps because:
- Each pixel's score depends only on the direction of its C-dimensional vector
- Magnitude variations across spatial locations don't affect scores
- The map naturally highlights regions where the student's reconstruction direction diverges from the teacher

**MSE per pixel** computes the squared magnitude of the difference vector. High-activation regions naturally produce larger differences even when the angular alignment is good. This creates false positives in high-activation regions and false negatives in low-activation regions.

**Gaussian smoothing (sigma=4)** on a 256×256 map blurs over ~8 pixels in each direction. This:
- Reduces noise from per-pixel feature comparison jitter
- Creates smoother anomaly regions that better align with human-perceived defect boundaries
- Improves PRO-AUC specifically because PRO measures per-region overlap — smoother maps have better region coverage

Our implementation had no gaussian smoothing, producing noisier anomaly maps.

---

## 6. Image-Level Anomaly Score

| | Official | Ours |
|---|---|---|
| **Method** | `max(anomaly_map)` | `topk_zscore_score` |

### Why this matters

**max** is the simplest possible image-level score: the hottest pixel determines the anomaly score. This works because:
- A single highly anomalous pixel is sufficient evidence of a defect
- The cosine anomaly map is well-calibrated (normal images have uniformly low values)
- No dependency on training statistics

**topk_zscore** computes z-scores (requires mean/std), takes the top 1%, and averages them. This:
- Depends on precomputed statistics that may not generalize
- Averages over multiple pixels, diluting strong single-pixel signals
- Adds complexity without clear benefit when the anomaly map is well-calibrated

The official `max` approach gives ~0.99 image AUROC. Our `topk_zscore` gave 0.46 — a clear sign the scoring method was fighting against the anomaly map's statistical properties.

---

## 7. Optimizer & Training

| | Official | Ours |
|---|---|---|
| **Optimizer** | `Adam(lr=0.005, betas=(0.5, 0.999))` | `AdamW(lr=0.001)` |
| **Scheduler** | None | CosineAnnealing |
| **Weight decay** | 0 | 1e-5 |
| **Epochs** | 200 | 300 |

### Why this matters

**beta1=0.5 (vs 0.9)**: This dramatically reduces momentum. Default Adam uses heavy momentum (beta1=0.9), meaning gradient updates are smoothed over ~10 steps. With beta1=0.5, the effective window is ~2 steps. This makes the optimizer more responsive to per-batch gradients, which is important for knowledge distillation where:
- The loss landscape changes as the student improves
- Different batches contain different texture patterns
- Aggressive adaptation helps the student quickly learn to reconstruct each pattern type

**Higher learning rate (0.005 vs 0.001)**: Combined with low momentum, this produces large, responsive parameter updates. The student network needs to quickly adapt its weights to minimize reconstruction error for normal patterns.

**No scheduler**: CosineAnnealing gradually reduces lr, which can prematurely slow convergence. The official training converges sufficiently in 200 epochs at constant lr=0.005.

**No weight decay**: Weight decay penalizes large weights, which acts as a regularizer that limits model capacity. For anomaly detection, we WANT the model to fully fit the normal training distribution — regularization that prevents this hurts performance.

---

## Summary: Why Our Results Were So Far Off

Our baseline metrics: Pixel AUROC 0.91, Image AUROC 0.46, PRO 0.13
Paper claims: Pixel AUROC ~0.97, Image AUROC ~0.99, PRO ~0.92

The gap came from **compounding errors across every component**:

1. **Wrong encoder** (resnet50 vs wide_resnet50_2): Less expressive teacher features → student has less to reconstruct → smaller normal/anomaly gap

2. **Too-shallow bottleneck** (OCBE vs BNLayer): Anomalous features pass through too easily → student reconstructs anomalies well → poor anomaly detection

3. **Wrong loss function** (whitened MSE vs cosine): Student optimizes for magnitude matching instead of directional alignment → poor calibration of anomaly maps

4. **Wrong anomaly map** (MSE-based vs cosine-based): Per-pixel scores dominated by activation magnitude → spatially incoherent maps → poor pixel AUROC and PRO

5. **Wrong image scoring** (topk_zscore vs max): Scoring method not calibrated to the anomaly map's statistics → 0.46 image AUROC

6. **Wrong optimizer** (AdamW with cosine schedule vs Adam with low momentum): Slower convergence + regularization that prevents full fitting → undertrained model

Each of these alone might cost 2-10% AUROC. Together, they compound catastrophically.

---

## File Changes Made

### New files
- `rd4ad/models/official_bn.py` — BNLayer (official bottleneck)
- `rd4ad/models/official_decoder.py` — OfficialDecoder (reverse ResNet)
- `configs/rd4ad_official.yaml` — official hyperparameters

### Modified files
- `rd4ad/models/encoder.py` — added `wide_resnet50_2` support via `arch` parameter
- `rd4ad/models/rd4ad.py` — `build_rd4ad()` now supports `bottleneck_type: "official"`
- `rd4ad/models/__init__.py` — exports BNLayer, OfficialDecoder
- `rd4ad/losses/rd4ad_loss.py` — added `cosine_loss()` function
- `rd4ad/losses/__init__.py` — exports cosine_loss
- `rd4ad/evaluation/anomaly_map.py` — added `cosine_anomaly_map()` function
- `rd4ad/evaluation/__init__.py` — exports cosine_anomaly_map
- `scripts/train.py` — supports official optimizer/scheduler/loss via config
- `scripts/evaluate.py` — supports cosine anomaly maps + max scoring via config
- `configs/base.yaml` — explicit defaults for custom variants
