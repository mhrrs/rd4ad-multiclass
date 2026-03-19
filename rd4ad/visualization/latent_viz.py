import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.manifold import TSNE


@torch.no_grad()
def collect_latent_embeddings(model, loader, device="cuda"):
    """
    Forward pass on all data, collect mu_pooled and labels.
    Returns: embeddings (N, feat_dim), labels (N,)
    """
    model.eval()
    all_mu, all_labels = [], []

    for xb, labels in loader:
        xb = xb.to(device, non_blocking=True)
        result = model(xb)
        mu = result["bottleneck_out"]["mu"]
        mu_pooled = mu.mean(dim=[2, 3]).cpu()
        all_mu.append(mu_pooled)
        all_labels.append(labels if isinstance(labels, torch.Tensor) else torch.tensor(labels))

    return torch.cat(all_mu), torch.cat(all_labels)


def plot_latent_space(model, loader, c_kl_loss=None, device="cuda",
                      method="tsne", class_names=None, save_path=None,
                      perplexity=30):
    """
    Visualize the latent space using t-SNE (or raw 2D PCA).

    Plots sample embeddings colored by class, with learned centers overlaid.
    """
    embeddings, labels = collect_latent_embeddings(model, loader, device)
    emb_np = embeddings.numpy()
    labels_np = labels.numpy().astype(int)

    num_classes = len(np.unique(labels_np))
    if class_names is None:
        class_names = [f"class_{i}" for i in range(num_classes)]

    # Get centers if available
    centers_np = None
    if c_kl_loss is not None:
        centers_np = c_kl_loss.center_loss.centers.detach().cpu().numpy()

    # Combine for joint projection
    if centers_np is not None:
        combined = np.vstack([emb_np, centers_np])
    else:
        combined = emb_np

    if method == "tsne":
        proj = TSNE(n_components=2, perplexity=min(perplexity, len(combined) - 1),
                     random_state=42).fit_transform(combined)
    else:
        from sklearn.decomposition import PCA
        proj = PCA(n_components=2).fit_transform(combined)

    sample_proj = proj[:len(emb_np)]
    center_proj = proj[len(emb_np):] if centers_np is not None else None

    # Print inter-center distances
    if centers_np is not None and len(centers_np) > 1:
        print("\n========== INTER-CENTER L2 DISTANCES ==========")
        dists = np.zeros((len(centers_np), len(centers_np)))
        for i in range(len(centers_np)):
            for j in range(len(centers_np)):
                dists[i, j] = np.linalg.norm(centers_np[i] - centers_np[j])
        # Print matrix header
        header = "            " + "  ".join(f"{class_names[j]:>10s}" for j in range(len(centers_np)))
        print(header)
        for i in range(len(centers_np)):
            row = f"{class_names[i]:>10s}  " + "  ".join(
                f"{dists[i,j]:>10.4f}" if j != i else f"{'—':>10s}"
                for j in range(len(centers_np))
            )
            print(row)
        # Closest pairs
        print("\nClosest pairs:")
        pairs = []
        for i in range(len(centers_np)):
            for j in range(i+1, len(centers_np)):
                pairs.append((dists[i,j], class_names[i], class_names[j]))
        pairs.sort()
        for d, a, b in pairs[:5]:
            print(f"  {a} <-> {b}: {d:.4f}")
        print(f"\nFarthest pair: {pairs[-1][1]} <-> {pairs[-1][2]}: {pairs[-1][0]:.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 9) if num_classes > 5 else (8, 6))
    colors = plt.cm.tab20(np.linspace(0, 1, max(num_classes, 20)))

    for i in range(num_classes):
        mask = labels_np == i
        ax.scatter(sample_proj[mask, 0], sample_proj[mask, 1],
                   c=[colors[i]], alpha=0.4, s=10, label=class_names[i])

    if center_proj is not None:
        for i in range(len(center_proj)):
            ax.scatter(center_proj[i, 0], center_proj[i, 1],
                       c=[colors[i]], marker="*", s=300, edgecolors="black",
                       linewidths=1.5, zorder=5)

    ax.legend(fontsize=9)
    ax.set_title(f"Latent Space ({method.upper()})")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150)
        print(f"Saved latent space plot to {save_path}")
    else:
        plt.show()
    plt.close()
