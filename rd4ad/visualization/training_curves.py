import json
import matplotlib.pyplot as plt
from pathlib import Path


def plot_training_curves(log_path, save_path=None):
    """
    Plot training loss components from a JSON log file.

    Expected log format: list of dicts with keys like
    'epoch', 'total_loss', 'rd4ad_loss', 'latent_loss', 'kl_loss',
    'center_loss', 'inter_class_loss', 'lr'
    """
    log_path = Path(log_path)
    with open(log_path) as f:
        logs = json.load(f)

    epochs = [e["epoch"] for e in logs]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Loss components
    if "total_loss" in logs[0]:
        ax1.plot(epochs, [e["total_loss"] for e in logs], label="total_loss", linewidth=2)
    if "rd4ad_loss" in logs[0]:
        ax1.plot(epochs, [e["rd4ad_loss"] for e in logs], label="rd4ad_loss", alpha=0.8)
    if "latent_loss" in logs[0]:
        ax1.plot(epochs, [e["latent_loss"] for e in logs], label="latent_loss", alpha=0.8)
    if "kl_loss" in logs[0]:
        ax1.plot(epochs, [e["kl_loss"] for e in logs], label="kl_loss", alpha=0.7, linestyle="--")
    if "center_loss" in logs[0]:
        ax1.plot(epochs, [e["center_loss"] for e in logs], label="center_loss", alpha=0.7, linestyle="--")
    if "inter_class_loss" in logs[0]:
        ax1.plot(epochs, [e["inter_class_loss"] for e in logs], label="inter_class_loss", alpha=0.7, linestyle="--")

    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss Components")
    ax1.legend(fontsize=8)
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)

    # Learning rate
    if "lr" in logs[0]:
        ax2.plot(epochs, [e["lr"] for e in logs], color="tab:red", label="lr")
        ax2.set_ylabel("Learning Rate")
        ax2.set_xlabel("Epoch")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150)
        print(f"Saved training curves to {save_path}")
    else:
        plt.show()
    plt.close()
