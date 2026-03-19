"""
Visualize the latent space of a trained model using t-SNE.

Usage:
    python scripts/visualize_latent.py --config configs/mce_multi_class.yaml --checkpoint path/to/final.pt
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rd4ad.models import build_rd4ad
from rd4ad.losses import C_KL_Loss
from rd4ad.data import build_loaders
from rd4ad.visualization.latent_viz import plot_latent_space
from rd4ad.utils import load_config, load_checkpoint


def main():
    config = load_config()

    ckpt_path = None
    for i, arg in enumerate(sys.argv):
        if arg == "--checkpoint" and i + 1 < len(sys.argv):
            ckpt_path = sys.argv[i + 1]
    if ckpt_path is None:
        raise ValueError("Specify --checkpoint path/to/checkpoint.pt")

    mc = config["model"]
    lc = config["loss"]
    dc = config["data"]
    tc = config["training"]
    oc = config.get("output", {})

    device = "cuda:0" if __import__("torch").cuda.is_available() else "cpu"
    class_names = [Path(r).name for r in dc["mvtec_roots"]]
    experiment_name = config["experiment"]["name"]
    save_dir = oc.get("save_dir", f"results/{experiment_name}").replace(
        "${experiment.name}", experiment_name
    )

    model = build_rd4ad(config).to(device)

    c_kl_loss = None
    if mc.get("bottleneck_type", "latent") != "oce":
        num_classes = lc.get("num_classes", len(dc["mvtec_roots"]))
        c_kl_loss = C_KL_Loss(
            num_classes=num_classes,
            feat_dim=mc.get("emb_dim", 512),
            lambda_center=lc.get("lambda_center", 0.5),
            lambda_kl=lc.get("lambda_kl", 0.01),
            lambda_inter=lc.get("lambda_inter", 1.0),
        ).to(device)

    load_checkpoint(ckpt_path, model, device, c_kl_loss=c_kl_loss)
    model.eval()

    train_loader, _, _ = build_loaders(
        dc["mvtec_roots"],
        batch_train=tc["batch_size"],
        batch_stats=tc["batch_size"],
        batch_test=1,
        img_size=tc.get("img_size", 256),
    )

    save_path = Path(save_dir) / "latent_space_tsne.png"
    plot_latent_space(model, train_loader, c_kl_loss=c_kl_loss,
                      device=device, class_names=class_names,
                      save_path=str(save_path))


if __name__ == "__main__":
    main()
