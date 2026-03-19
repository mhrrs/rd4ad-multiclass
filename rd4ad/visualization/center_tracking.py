import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def plot_center_distances(checkpoint_paths, class_names=None, save_path=None):
    """
    Track pairwise L2 distances between class centers across training checkpoints.

    Args:
        checkpoint_paths: list of checkpoint file paths (ordered by epoch)
        class_names: optional list of class name strings
        save_path: where to save the plot
    """
    epochs = []
    pair_distances = {}

    for ckpt_path in checkpoint_paths:
        ckpt = torch.load(ckpt_path, map_location="cpu")

        # Extract epoch number from checkpoint
        epoch = ckpt.get("info", {}).get("epochs_trained", 0) or ckpt.get("info", {}).get("epochs", 0)
        epochs.append(epoch)

        # Try to find centers in checkpoint
        centers = None
        for key in ["c_kl_loss", "c_kl"]:
            if key in ckpt:
                state = ckpt[key]
                for k, v in state.items():
                    if "centers" in k:
                        centers = v
                        break

        if centers is None:
            continue

        num_classes = centers.shape[0]
        if class_names is None:
            class_names = [f"class_{i}" for i in range(num_classes)]

        for i in range(num_classes):
            for j in range(i + 1, num_classes):
                pair_key = f"{class_names[i]} vs {class_names[j]}"
                dist = torch.norm(centers[i] - centers[j], p=2).item()
                if pair_key not in pair_distances:
                    pair_distances[pair_key] = []
                pair_distances[pair_key].append(dist)

    if not pair_distances:
        print("No center data found in checkpoints.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    for pair_key, distances in pair_distances.items():
        ax.plot(epochs[:len(distances)], distances, marker="o", markersize=3, label=pair_key)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("L2 Distance")
    ax.set_title("Inter-Class Center Distances Over Training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150)
        print(f"Saved center tracking plot to {save_path}")
    else:
        plt.show()
    plt.close()
