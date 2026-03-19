"""
Automated hyperparameter sweep runner.

Runs a grid/random search over latent loss hyperparameters using run_sweep.py
as the objective function. Logs all results and identifies the best configuration.

Usage:
    python scripts/sweep_runner.py --config configs/mce_multi_class.yaml --budget-epochs 50 --num-trials 20
    python scripts/sweep_runner.py --config configs/mce_multi_class.yaml --budget-epochs 50 --mode grid
"""

import sys
import json
import subprocess
import itertools
import random
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# Default search space
SEARCH_SPACE = {
    "loss.lambda_latent": [0.01, 0.05, 0.1, 0.2, 0.5],
    "loss.lambda_center": [0.1, 0.5, 1.0, 2.0],
    "loss.lambda_kl": [0.001, 0.005, 0.01, 0.05],
    "loss.lambda_inter": [0.5, 1.0, 2.0, 5.0],
    "loss.margin": [0.5, 1.0, 2.0],
}

# Focused search: smaller grid around promising regions (pre-sweep defaults)
FOCUSED_SPACE = {
    "loss.lambda_latent": [0.05, 0.1, 0.15, 0.2],
    "loss.lambda_center": [0.3, 0.5, 0.8, 1.0],
    "loss.lambda_kl": [0.005, 0.01, 0.02],
    "loss.lambda_inter": [0.5, 1.0, 1.5, 2.0],
    "loss.margin": [0.5, 1.0, 1.5],
}

# Insight-driven search: zoomed in around Trial 5 best (img_auroc=0.9760)
# Key insight: stronger center (1.0), higher KL (0.05), tighter margin (0.5)
INSIGHT_SPACE = {
    "loss.lambda_latent": [0.05, 0.08, 0.1, 0.12, 0.15],
    "loss.lambda_center": [0.8, 1.0, 1.2, 1.5, 2.0],
    "loss.lambda_kl": [0.03, 0.05, 0.07, 0.1],
    "loss.lambda_inter": [0.5, 0.8, 1.0, 1.5],
    "loss.margin": [0.3, 0.5, 0.7],
}

# Sensitivity analysis: vary one param at a time from best config
BEST_CONFIG = {
    "loss.lambda_latent": 0.1,
    "loss.lambda_center": 1.0,
    "loss.lambda_kl": 0.05,
    "loss.lambda_inter": 1.0,
    "loss.margin": 0.5,
}

SENSITIVITY_SWEEPS = {
    "loss.lambda_latent": [0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5],
    "loss.lambda_center": [0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0],
    "loss.lambda_kl": [0.001, 0.005, 0.01, 0.03, 0.05, 0.07, 0.1, 0.2],
    "loss.lambda_inter": [0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0],
    "loss.margin": [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
}


def parse_metric(output: str, metric_name: str = "image_auroc") -> float:
    """Extract METRIC value from run_sweep.py output."""
    for line in output.split("\n"):
        if f"METRIC {metric_name}=" in line:
            return float(line.split("=")[1].strip())
    return 0.0


def run_experiment(config_path: str, budget_epochs: int, params: dict) -> dict:
    """Run a single experiment and return results."""
    cmd = [
        sys.executable, "scripts/run_sweep.py",
        "--config", config_path,
        f"--training.epochs={budget_epochs}",
    ]
    for key, value in params.items():
        if key.startswith("__"):
            continue  # skip metadata keys
        cmd.append(f"--{key}={value}")

    print(f"\n{'='*60}")
    print(f"Running: {' '.join(f'{k}={v}' for k, v in params.items())}")
    print(f"{'='*60}")

    start = time.time()
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=1800  # 30 min timeout
        )
        elapsed = time.time() - start
        output = result.stdout + result.stderr

        image_auroc = parse_metric(output, "image_auroc")
        pixel_auroc = parse_metric(output, "pixel_auroc")
        combined = parse_metric(output, "combined")

        return {
            "params": params,
            "image_auroc": image_auroc,
            "pixel_auroc": pixel_auroc,
            "combined": combined,
            "elapsed_seconds": elapsed,
            "success": result.returncode == 0,
            "error": result.stderr[-500:] if result.returncode != 0 else None,
        }
    except subprocess.TimeoutExpired:
        return {
            "params": params,
            "image_auroc": 0.0,
            "pixel_auroc": 0.0,
            "combined": 0.0,
            "elapsed_seconds": 1800,
            "success": False,
            "error": "Timeout (30 min)",
        }


def generate_random_trials(num_trials: int, space: dict) -> list:
    """Generate random parameter combinations."""
    trials = []
    for _ in range(num_trials):
        params = {k: random.choice(v) for k, v in space.items()}
        trials.append(params)
    return trials


def generate_grid_trials(space: dict) -> list:
    """Generate all grid combinations."""
    keys = list(space.keys())
    values = list(space.values())
    trials = []
    for combo in itertools.product(*values):
        trials.append(dict(zip(keys, combo)))
    return trials


def generate_sensitivity_trials() -> list:
    """Generate one-at-a-time sensitivity analysis from best config."""
    trials = []
    for param_name, values in SENSITIVITY_SWEEPS.items():
        for val in values:
            params = BEST_CONFIG.copy()
            params[param_name] = val
            params["__sensitivity_param"] = param_name
            params["__sensitivity_value"] = val
            trials.append(params)
    return trials


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--budget-epochs", type=int, default=50)
    parser.add_argument("--num-trials", type=int, default=20)
    parser.add_argument("--mode", choices=["random", "grid", "focused", "insight", "sensitivity"], default="random")
    parser.add_argument("--output", default="results/sweep_results.json")
    args = parser.parse_args()

    if args.mode == "grid":
        trials = generate_grid_trials(FOCUSED_SPACE)
        print(f"Grid search: {len(trials)} total combinations")
        if len(trials) > 50:
            print(f"Warning: {len(trials)} trials will take a long time. Consider --mode random.")
    elif args.mode == "focused":
        trials = generate_random_trials(args.num_trials, FOCUSED_SPACE)
    elif args.mode == "insight":
        trials = generate_random_trials(args.num_trials, INSIGHT_SPACE)
        print(f"Insight-driven search: zoomed around best config from initial sweep")
    elif args.mode == "sensitivity":
        trials = generate_sensitivity_trials()
        # Strip metadata keys before running
        print(f"Sensitivity analysis: {len(trials)} trials (one param varied at a time from best config)")
        print(f"Best config: {BEST_CONFIG}")
    else:
        trials = generate_random_trials(args.num_trials, SEARCH_SPACE)

    print(f"Mode: {args.mode} | Trials: {len(trials)} | Budget: {args.budget_epochs} epochs")
    print(f"Config: {args.config}")

    all_results = []
    best_auroc = 0.0
    best_params = None

    for i, params in enumerate(trials):
        print(f"\n[{i+1}/{len(trials)}]")
        # Preserve sensitivity metadata in results but not in subprocess
        sensitivity_param = params.get("__sensitivity_param")
        sensitivity_value = params.get("__sensitivity_value")
        result = run_experiment(args.config, args.budget_epochs, params)
        if sensitivity_param:
            result["sensitivity_param"] = sensitivity_param
            result["sensitivity_value"] = sensitivity_value
        all_results.append(result)

        if result["success"] and result["image_auroc"] > best_auroc:
            best_auroc = result["image_auroc"]
            best_params = params.copy()

        print(f"  image_auroc={result['image_auroc']:.4f} | "
              f"pixel_auroc={result['pixel_auroc']:.4f} | "
              f"time={result['elapsed_seconds']:.0f}s | "
              f"{'OK' if result['success'] else 'FAIL'}")
        print(f"  BEST so far: {best_auroc:.4f} with {best_params}")

        # Save intermediate results after each trial
        sweep_data = {
            "timestamp": datetime.now().isoformat(),
            "config": args.config,
            "budget_epochs": args.budget_epochs,
            "mode": args.mode,
            "num_completed": i + 1,
            "best_image_auroc": best_auroc,
            "best_params": best_params,
            "trials": all_results,
        }
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(sweep_data, f, indent=2)

    # Final summary
    print(f"\n{'='*60}")
    print(f"SWEEP COMPLETE: {len(all_results)} trials")
    print(f"{'='*60}")
    print(f"Best image AUROC: {best_auroc:.4f}")
    print(f"Best params: {json.dumps(best_params, indent=2)}")

    # Top 5
    successful = [r for r in all_results if r["success"]]
    successful.sort(key=lambda r: r["image_auroc"], reverse=True)
    print(f"\nTop 5:")
    for i, r in enumerate(successful[:5]):
        print(f"  {i+1}. auroc={r['image_auroc']:.4f} | {r['params']}")

    # Sensitivity-specific summary: show best value for each param
    if args.mode == "sensitivity":
        print(f"\n{'='*60}")
        print("SENSITIVITY ANALYSIS")
        print(f"{'='*60}")
        print(f"Baseline (best config): {BEST_CONFIG}")
        for param_name in SENSITIVITY_SWEEPS:
            param_trials = [r for r in successful if r.get("sensitivity_param") == param_name]
            if not param_trials:
                continue
            param_trials.sort(key=lambda r: r["image_auroc"], reverse=True)
            print(f"\n  {param_name}:")
            for r in param_trials:
                val = r["sensitivity_value"]
                auroc = r["image_auroc"]
                is_best = (val == BEST_CONFIG.get(param_name))
                marker = " <-- best config" if is_best else ""
                print(f"    {val:>8} → {auroc:.4f}{marker}")

    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
