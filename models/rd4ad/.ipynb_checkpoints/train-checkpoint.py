# train.py
import os
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import RD4AD, Encoder, OCBE, Decoder, EMB_DIM
from utils import rd4ad_loss, compute_teacher_stats, build_loaders

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ---- Config ----
BATCH_TRAIN   = 16
BATCH_STATS   = 16
BATCH_TEST    = 1
LR            = 1e-3
WD            = 1e-5
EPOCHS        = 300
IMG_SIZE      = 256
RUN_NAME      = "rd4ad_oce_v1"
SAVE_DIR      = f"results/{RUN_NAME}"
USE_COSINE    = True   # start simple
COSINE_WEIGHT = 0.5

MVTEC_CLASS_ROOT = os.getenv(
    "MVTEC_CLASS_ROOT",
    # r"/home/data/mvtec/metal_nut",   # <- change this for your machine
    r"/home/data/mvtec/cable",
)
print("=====================================================")
print(MVTEC_CLASS_ROOT)
os.makedirs(SAVE_DIR, exist_ok=True)


def main():
    # load singular meta model
    encoder = Encoder(pretrained=True)
    ocbe    = OCBE(emb_dim=EMB_DIM)
    decoder = Decoder(emb_dim=EMB_DIM)
    model   = RD4AD(encoder, decoder, ocbe).to(device)

    # Params to train (encoder has requires_grad=False)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"# trainable params: {sum(p.numel() for p in trainable_params):,}")

    optim = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=EPOCHS, eta_min=1e-5
    )

    scaler = GradScaler(enabled=device.startswith("cuda"))

    # --- Data ---
    train_loader, stats_loader, test_loader = build_loaders(
        MVTEC_CLASS_ROOT,
        batch_train=BATCH_TRAIN,
        batch_stats=BATCH_STATS,
        batch_test=BATCH_TEST,
        img_size=IMG_SIZE,
        num_workers=6,
    )

    # --- Teacher stats (μ/σ) ---
    # Use encoder directly here
    mu, sd = compute_teacher_stats(model.encoder.to(device), stats_loader)
    print("Computed teacher stats.")

    # --- Train loop ---
    for ep in range(EPOCHS):
        model.train()
        model.encoder.eval() # don't delete this, pytorch is weird
        running = 0.0

        for xb, _ in tqdm(train_loader, desc=f"epoch {ep+1}/{EPOCHS}"):
            xb = xb.to(device, non_blocking=True)

            with autocast(enabled=device.startswith("cuda")):
                teacher_feats, student_feats, phi = model(xb)
                loss = rd4ad_loss(
                    teacher_feats,
                    student_feats,
                    mu,
                    sd,
                    use_cosine=USE_COSINE,
                    cosine_weight=COSINE_WEIGHT,
                )

            optim.zero_grad(set_to_none=True)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                optim.step()

            running += loss.item()

        sched.step()
        avg_loss = running / max(len(train_loader), 1)
        print(f"[{ep+1:03d}/{EPOCHS}] loss={avg_loss:.4f} lr={sched.get_last_lr()[0]:.2e}")

        # checkpoint every 10 epochs
        if (ep + 1) % 10 == 0:
            ckpt_path = Path(SAVE_DIR) / f"{RUN_NAME}_ep{ep+1}.pt"
            torch.save(
                {
                    "encoder": model.encoder.state_dict(),  # mostly for reproducibility
                    "ocbe": model.ocbe.state_dict(),
                    "decoder": model.decoder.state_dict(),
                    "mu": {k: v.cpu() for k, v in mu.items()},
                    "sd": {k: v.cpu() for k, v in sd.items()},
                    "info": {
                        "epochs_trained": ep + 1,
                        "mvtec_class_root": MVTEC_CLASS_ROOT,
                    },
                },
                ckpt_path,
            )
            print(f"Saved checkpoint: {ckpt_path}")

    # final save
    final_path = Path(SAVE_DIR) / f"{RUN_NAME}_final.pt"
    torch.save({
        "encoder": encoder.state_dict(),
        "ocbe": ocbe.state_dict(),
        "decoder": decoder.state_dict(),
        "mu": {k: v.cpu() for k, v in mu.items()},
        "sd": {k: v.cpu() for k, v in sd.items()},
        "info": {
            "epochs": EPOCHS,
            "mvtec_class_root": MVTEC_CLASS_ROOT,
            # "depth_per_level": depth_per_level,
            # "width": WIDTH,
            "emb_dim": EMB_DIM,
            # "dec_out": DEC_OUT,
        },
    }, ckpt_path)
    print(f"Training complete. Model saved to: {final_path}")


if __name__ == "__main__":
    main()
