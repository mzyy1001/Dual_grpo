#!/usr/bin/env python3
"""Analyze Dual-GRPO vs GRPO comparison results."""

import argparse
import json
import os
from pathlib import Path
from collections import defaultdict

import numpy as np


def load_metrics(results_dir: str) -> dict:
    """Load metrics from all experiment directories."""
    results = defaultdict(list)
    base = Path(results_dir)

    for exp_dir in sorted(base.iterdir()):
        if not exp_dir.is_dir():
            continue
        exp_name = exp_dir.name

        for seed_dir in sorted(exp_dir.iterdir()):
            if not seed_dir.is_dir():
                continue
            metrics_file = seed_dir / "metrics.json"
            if not metrics_file.exists():
                continue

            with open(metrics_file) as f:
                metrics = json.load(f)

            results[exp_name].append(metrics)

    return dict(results)


def extract_final_metrics(metrics_list: list) -> dict:
    """Extract final eval accuracy and training metrics from a run."""
    # Find last entry with eval data
    for entry in reversed(metrics_list):
        if "eval/accuracy" in entry:
            return entry
    # Fallback to last entry
    return metrics_list[-1] if metrics_list else {}


def print_comparison_table(results: dict):
    """Print a formatted comparison table."""
    print("\n" + "=" * 80)
    print(" DUAL-GRPO COMPARISON RESULTS")
    print("=" * 80)

    # Header
    print(f"\n{'Experiment':<30} {'Accuracy':>10} {'Std':>8} {'Reward':>10} {'Seeds':>6}")
    print("-" * 70)

    summary = {}
    for exp_name, runs in sorted(results.items()):
        accs = []
        rewards = []
        for run in runs:
            final = extract_final_metrics(run)
            if "eval/accuracy" in final:
                accs.append(final["eval/accuracy"])
            if "reward/accuracy" in final:
                rewards.append(final["reward/accuracy"])

        if accs:
            mean_acc = np.mean(accs)
            std_acc = np.std(accs)
            mean_rew = np.mean(rewards) if rewards else 0
            print(f"{exp_name:<30} {mean_acc:>9.1%} {std_acc:>7.1%} {mean_rew:>9.1%} {len(accs):>6}")
            summary[exp_name] = {"accuracy": mean_acc, "std": std_acc, "n_seeds": len(accs)}

    print("-" * 70)

    # Statistical comparisons
    if "grpo_baseline" in summary and any("dual_grpo" in k for k in summary):
        print("\n--- Key Comparisons ---")
        baseline = summary.get("grpo_baseline", {})
        for name, data in sorted(summary.items()):
            if "dual_grpo" in name:
                delta = data["accuracy"] - baseline.get("accuracy", 0)
                print(f"  {name} vs baseline: {delta:+.1%}")

        # G=2 comparison (key hypothesis)
        g2_baseline = summary.get("grpo_baseline_g2", {})
        g2_dual = summary.get("dual_grpo_mlp_g2", {})
        if g2_baseline and g2_dual:
            print(f"\n  KEY: Dual-GRPO G=2 ({g2_dual['accuracy']:.1%}) vs "
                  f"GRPO G=4 ({baseline.get('accuracy', 0):.1%})")
            if g2_dual["accuracy"] >= baseline.get("accuracy", 0) * 0.95:
                print("  ✓ SSR enables 2x rollout reduction!")
            else:
                print("  ✗ SSR does not fully compensate for fewer rollouts")


def print_learning_curves(results: dict):
    """Print learning curve summaries."""
    print("\n--- Learning Curves (eval accuracy over training) ---")
    for exp_name, runs in sorted(results.items()):
        eval_points = defaultdict(list)
        for run in runs:
            for entry in run:
                if "eval/accuracy" in entry:
                    eval_points[entry["step"]].append(entry["eval/accuracy"])

        if eval_points:
            print(f"\n  {exp_name}:")
            for step in sorted(eval_points.keys()):
                vals = eval_points[step]
                print(f"    step {step:>5}: {np.mean(vals):.1%} ± {np.std(vals):.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="outputs", help="Base results directory")
    parser.add_argument("--curves", action="store_true", help="Show learning curves")
    args = parser.parse_args()

    results = load_metrics(args.results_dir)

    if not results:
        print(f"No results found in {args.results_dir}")
        return

    print_comparison_table(results)

    if args.curves:
        print_learning_curves(results)


if __name__ == "__main__":
    main()
