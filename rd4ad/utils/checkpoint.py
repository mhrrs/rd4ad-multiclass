import torch
from pathlib import Path


def save_checkpoint(path, model, mu_stats, sd_stats, config,
                    epoch=None, optimizer=None, scheduler=None,
                    c_kl_loss=None, amap_stats=None, metrics=None,
                    train_log=None):
    """Save a standardized checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "config": config,
        "ocbe": model.ocbe.state_dict(),
        "decoder": model.decoder.state_dict(),
        "mu": {k: v.cpu() for k, v in mu_stats.items()},
        "sd": {k: v.cpu() for k, v in sd_stats.items()},
        "info": {"epochs_trained": epoch},
    }

    if c_kl_loss is not None:
        ckpt["c_kl_loss"] = c_kl_loss.state_dict()
    if scheduler is not None:
        ckpt["scheduler"] = scheduler.state_dict()
    if amap_stats is not None:
        ckpt["amap"] = amap_stats
    if metrics is not None:
        ckpt["metrics"] = metrics
    if train_log is not None:
        ckpt["train_log"] = train_log

    torch.save(ckpt, path)
    print(f"Saved checkpoint: {path}")


def load_checkpoint(path, model, device="cuda", c_kl_loss=None,
                    optimizer=None, scheduler=None):
    """Load a checkpoint into model (and optionally loss/optimizer/scheduler)."""
    ckpt = torch.load(path, map_location=device)

    if "encoder" in ckpt:
        model.encoder.load_state_dict(ckpt["encoder"])
    model.ocbe.load_state_dict(ckpt["ocbe"])
    model.decoder.load_state_dict(ckpt["decoder"])

    mu_stats = {k: v.to(device) for k, v in ckpt["mu"].items()}
    sd_stats = {k: v.to(device) for k, v in ckpt["sd"].items()}

    if c_kl_loss is not None and "c_kl_loss" in ckpt:
        c_kl_loss.load_state_dict(ckpt["c_kl_loss"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])

    return {
        "mu_stats": mu_stats,
        "sd_stats": sd_stats,
        "config": ckpt.get("config"),
        "amap_stats": ckpt.get("amap"),
        "info": ckpt.get("info", {}),
        "metrics": ckpt.get("metrics"),
        "train_log": ckpt.get("train_log"),
    }
