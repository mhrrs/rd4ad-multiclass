# train.py
import os
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import RD4AD, Encoder, LatentOCBE, Decoder, EMB_DIM
from utils import rd4ad_loss, compute_teacher_stats, C_KL_Loss #, build_loaders
from loaders import build_loaders

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ---- Config ----
BATCH_TRAIN   = 4
BATCH_STATS   = 4
BATCH_TEST    = 1
LR            = 1e-3
WD            = 1e-5
EPOCHS        = 300
IMG_SIZE      = 256
RUN_NAME      = "rd4ad_mce_single_class"
SAVE_DIR      = f"results/{RUN_NAME}"
USE_COSINE    = True   # start simple
COSINE_WEIGHT = 0.5

MVTEC_CLASS_ROOT = os.getenv(
    "MVTEC_CLASS_ROOT",
    r"/home/data/mvtec/metal_nut",   # <- change this for your machine
)
print("=====================================================")
print(MVTEC_CLASS_ROOT)
os.makedirs(SAVE_DIR, exist_ok=True)


def main():
    # load singular meta model
    encoder = Encoder(pretrained=True)
    ocbe    = LatentOCBE(emb_dim=EMB_DIM)
    decoder = Decoder(emb_dim=EMB_DIM)
    model   = RD4AD(encoder, decoder, ocbe).to(device)

    # Params to train (encoder has requires_grad=False)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"# trainable params: {sum(p.numel() for p in trainable_params):,}")

    optim = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=EPOCHS, eta_min=1e-5
    )

    # parameters for loss function
    latent_dim = 512
    lambda_inter = 1
    lambda_latent = 0.1
    num_classes = 3
    lambda_center= 0.5
    lambda_kl = 0.01
    c_kl_loss = C_KL_Loss(num_classes=num_classes, lambda_center=lambda_center, lambda_kl=lambda_kl, feat_dim=latent_dim, lambda_inter=lambda_inter, device=device)

    scaler = GradScaler(enabled=device.startswith("cuda"))

    # --- Data ---
    # train_loader, stats_loader, test_loader = build_loaders(
    #     MVTEC_CLASS_ROOT,
    #     batch_train=BATCH_TRAIN,
    #     batch_stats=BATCH_STATS,
    #     batch_test=BATCH_TEST,
    #     img_size=IMG_SIZE,
    #     num_workers=6,
    # )

    train_loader, stats_loader, test_loader = build_loaders(
        [
            "/home/data/mvtec/metal_nut",
            # "/home/data/mvtec/bottle",
            # "/home/data/mvtec/cable",
        ],
        batch_train=256,
        batch_stats=256,
        batch_test=1,
        img_size=256,
    )


    # --- Teacher stats (μ/σ) ---
    # Use encoder directly here
    mu_stats, sd_stats = compute_teacher_stats(model.encoder.to(device), stats_loader)
    print("Computed teacher stats.")

    # --- Train loop ---
    for ep in range(EPOCHS):
        model.train()
        model.encoder.eval() # don't delete this, pytorch will train encoder even if you declare it in class
        running = 0.0

        for xb, labels in tqdm(train_loader, desc=f"epoch {ep+1}/{EPOCHS}"):
            xb = xb.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()

            optim.zero_grad(set_to_none=True) # ?

            with autocast(enabled=device.startswith("cuda")):
                teacher_feats, student_feats, mu_latent, logvar_latent = model(xb)

                # KD loss (exactly RD4AD’s cosine feature loss)
                L_kd = rd4ad_loss(teacher_feats, student_feats, mu_stats, sd_stats, use_cosine=True)
                
                # latent loss using environment labels env_labels
                mu_pooled = mu_latent.mean(dim=[2, 3])
                logvar_pooled = logvar_latent.mean(dim=[2, 3])
                L_latent = c_kl_loss(mu_pooled, logvar_pooled, labels)

                # combined loss
                L_total = L_kd + lambda_latent * L_latent

            if scaler.is_enabled():
                scaler.scale(L_total).backward()
                scaler.step(optim)
                scaler.update()
            else:
                L_total.backward()
                optim.step()

            running += L_total.item()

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
                    "mu": {k: v.cpu() for k, v in mu_stats.items()},
                    "sd": {k: v.cpu() for k, v in sd_stats.items()},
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
        "mu": {k: v.cpu() for k, v in mu_stats.items()},
        "sd": {k: v.cpu() for k, v in sd_stats.items()},
        "info": {
            "epochs": EPOCHS,
            "mvtec_class_root": MVTEC_CLASS_ROOT,
            "emb_dim": EMB_DIM,
        },
    }, ckpt_path)
    print(f"Training complete. Model saved to: {final_path}")


if __name__ == "__main__":
    main()
