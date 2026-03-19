"""
Ablation study: systematically disable each latent loss component to measure
its individual contribution to multi-class anomaly detection.

Experiments:
  1. Full MCE (all components)
  2. No center loss (lambda_center=0)
  3. No KL divergence (lambda_kl=0)
  4. No inter-class separation (lambda_inter=0)
  5. No latent loss at all (lambda_latent=0) — equivalent to adding VAE noise with no structure
  6. Deterministic bottleneck (official baseline, no VAE at all)

Usage:
    python scripts/run_ablation.py --config configs/mce_multi_class.yaml --budget-epochs 50
    python scripts/run_ablation.py --config configs/mce_multi_class.yaml --budget-epochs 200 --full
"""

import sys
import json
import subprocess
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


ABLATIONS = {
    "full_mce": {
        "description": "Full MCE (all loss components)",
        "overrides": {},  # use config defaults
    },
    "no_center": {
        "description": "No center loss (lambda_center=0)",
        "overrides": {"loss.lambda_center": 0.0},
    },
    "no_kl": {
        "description": "No KL divergence (lambda_kl=0)",
        "overrides": {"loss.lambda_kl": 0.0},
    },
    "no_inter": {
        "description": "No inter-class separation (lambda_inter=0)",
        "overrides": {"loss.lambda_inter": 0.0},
    },
    "no_latent": {
        "description": "No latent loss (lambda_latent=0) — VAE noise only",
        "overrides": {"loss.lambda_latent": 0.0},
    },
    "center_only": {
        "description": "Center loss only (no KL, no inter)",
        "overrides": {"loss.lambda_kl": 0.0, "loss.lambda_inter": 0.0},
    },
    "kl_only": {
        "description": "KL only (no center, no inter)",
        "overrides": {"loss.lambda_center": 0.0, "loss.lambda_inter": 0.0},
    },
}


def parse_metrics(output: str) -> dict:
    """Extract all METRIC values from run_sweep.py output."""
    metrics = {}
    for line in output.split("\n"):
        if "METRIC " in line:
            parts = line.split("METRIC ")[1].strip()
            key, val = parts.split("=")
            metrics[key] = float(val)
    return metrics


def run_experiment(config_path: str, budget_epochs: int, overrides: dict) -> dict:
    cmd = [
        sys.executable, "scripts/run_sweep.py",
        "--config", config_path,
        f"--training.epochs={budget_epochs}",
    ]
    for key, value in overrides.items():
        cmd.append(f"--{key}={value}")

    start = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        elapsed = time.time() - start
        metrics = parse_metrics(result.stdout)
        return {
            "metrics": metrics,
            "elapsed_seconds": elapsed,
            "success": result.returncode == 0,
            "error": result.stderr[-500:] if result.returncode != 0 else None,
        }
    except subprocess.TimeoutExpired:
        return {"metrics": {}, "elapsed_seconds": 3600, "success": False, "error": "Timeout"}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--budget-epochs", type=int, default=50)
    parser.add_argument("--output", default="results/ablation_results.json")
    parser.add_argument("--full", action="store_true", help="Run all ablations (default: skip slow ones)")
    args = parser.parse_args()

    ablations_to_run = ABLATIONS
    if not args.full:
        # Skip the single-component ablations for quick runs
        ablations_to_run = {k: v for k, v in ABLATIONS.items()
                           if k in ("full_mce", "no_center", "no_kl", "no_inter", "no_latent")}

    print(f"Running {len(ablations_to_run)} ablation experiments at {args.budget_epochs} epochs each")
    print(f"Config: {args.config}\n")

    all_results = {}

    for name, ablation in ablations_to_run.items():
        print(f"\n{'='*60}")
        print(f"ABLATION: {name} — {ablation['description']}")
        print(f"Overrides: {ablation['overrides']}")
        print(f"{'='*60}")

        result = run_experiment(args.config, args.budget_epochs, ablation["overrides"])
        all_results[name] = {
            "description": ablation["description"],
            "overrides": ablation["overrides"],
            **result,
        }

        if result["success"]:
            m = result["metrics"]
            print(f"  image_auroc={m.get('image_auroc', 0):.4f}  "
                  f"pixel_auroc={m.get('pixel_auroc', 0):.4f}  "
                  f"time={result['elapsed_seconds']:.0f}s")
        else:
            print(f"  FAILED: {result.get('error', 'unknown')}")

        # Save incrementally
        output_data = {
            "timestamp": datetime.now().isoformat(),
            "config": args.config,
            "budget_epochs": args.budget_epochs,
            "ablations": all_results,
        }
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)

    # Summary table
    print(f"\n{'='*60}")
    print(f"ABLATION SUMMARY")
    print(f"{'='*60}")
    print(f"{'Experiment':<20} {'Image AUROC':>12} {'Pixel AUROC':>12} {'Delta':>8}")
    print("-" * 56)

    baseline_auroc = all_results.get("full_mce", {}).get("metrics", {}).get("image_auroc", 0)
    for name, res in all_results.items():
        if res["success"]:
            m = res["metrics"]
            img = m.get("image_auroc", 0)
            px = m.get("pixel_auroc", 0)
            delta = img - baseline_auroc
            marker = "" if name == "full_mce" else f"{delta:+.4f}"
            print(f"{name:<20} {img:>12.4f} {px:>12.4f} {marker:>8}")

    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
