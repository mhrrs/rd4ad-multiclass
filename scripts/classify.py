"""
Classify a single image or directory using the learned latent centers.

Usage:
    python scripts/classify.py --config configs/mce_multi_class.yaml --checkpoint path/to/final.pt --input image.png
    python scripts/classify.py --config configs/mce_multi_class.yaml --checkpoint path/to/final.pt --input test_images/
"""

import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rd4ad.models import build_rd4ad
from rd4ad.losses import C_KL_Loss
from rd4ad.data.transforms import build_transforms
from rd4ad.evaluation import anomaly_map_from_feats
from rd4ad.evaluation.classifier import LatentClassifier
from rd4ad.visualization import save_overlay_rd4ad
from rd4ad.utils import load_config, load_checkpoint


def main():
    config = load_config()

    # Parse CLI args
    ckpt_path, input_path = None, None
    for i, arg in enumerate(sys.argv):
        if arg == "--checkpoint" and i + 1 < len(sys.argv):
            ckpt_path = sys.argv[i + 1]
        if arg == "--input" and i + 1 < len(sys.argv):
            input_path = sys.argv[i + 1]

    if ckpt_path is None or input_path is None:
        print("Usage: python scripts/classify.py --config CONFIG --checkpoint CKPT --input IMAGE")
        sys.exit(1)

    mc = config["model"]
    lc = config["loss"]
    dc = config["data"]
    tc = config["training"]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    img_size = tc.get("img_size", 256)
    class_names = [Path(r).name for r in dc["mvtec_roots"]]

    # Build and load model
    model = build_rd4ad(config).to(device)
    num_classes = lc.get("num_classes", len(dc["mvtec_roots"]))
    c_kl_loss = C_KL_Loss(
        num_classes=num_classes,
        feat_dim=mc.get("emb_dim", 512),
        lambda_center=lc.get("lambda_center", 0.5),
        lambda_kl=lc.get("lambda_kl", 0.01),
        lambda_inter=lc.get("lambda_inter", 1.0),
        margin=lc.get("margin", 1.0),
    ).to(device)

    ckpt_data = load_checkpoint(ckpt_path, model, device, c_kl_loss=c_kl_loss)
    mu_stats, sd_stats = ckpt_data["mu_stats"], ckpt_data["sd_stats"]
    model.eval()

    classifier = LatentClassifier(model, c_kl_loss, class_names=class_names, device=device)
    transform = build_transforms(img_size)

    # Collect images
    input_path = Path(input_path)
    if input_path.is_dir():
        image_paths = sorted(input_path.glob("*.png")) + sorted(input_path.glob("*.jpg"))
    else:
        image_paths = [input_path]

    out_dir = Path("results/classify_output")
    out_dir.mkdir(parents=True, exist_ok=True)

    for img_path in image_paths:
        img = Image.open(img_path).convert("RGB")
        x = transform(img).unsqueeze(0).to(device)

        pred_classes, distances, confidences = classifier.predict(x)

        with torch.no_grad():
            result = model(x)
            amap = anomaly_map_from_feats(
                result["teacher_feats"], result["student_feats"],
                mu_stats, sd_stats, img_size
            )

        pred_idx = pred_classes[0].item()
        pred_name = class_names[pred_idx]
        conf = confidences[0, pred_idx].item()
        anomaly_score = amap[0, 0].cpu().max().item()

        print(f"\n{img_path.name}:")
        print(f"  Predicted class: {pred_name} (confidence: {conf:.1%})")
        print(f"  Anomaly score: {anomaly_score:.4f}")
        print(f"  Distances: {', '.join(f'{class_names[i]}={distances[0,i]:.3f}' for i in range(len(class_names)))}")

        title = f"Pred: {pred_name} ({conf:.0%}) | Anomaly: {anomaly_score:.3f}"
        save_path = out_dir / f"classify_{img_path.stem}.png"
        save_overlay_rd4ad(x[0].cpu(), amap[0, 0].cpu(), save_path, title_text=title)

    print(f"\nOverlay outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
