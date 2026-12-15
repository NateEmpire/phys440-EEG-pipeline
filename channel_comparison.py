#!/usr/bin/env python3

import argparse
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Seed-to-group mapping from experiment notes
SEED_GROUPS = {
    "All channels": [67, 70, 71],
    "Only frontal": [68, 72, 73],
    "All but frontal": [69, 74, 75],
    "Central-parietal": [76, 77, 78],
    "All but central-parietal": [79, 80, 81],
    "Temporal": [82, 83, 84],
    "All but temporal": [85, 86, 87],
    "Occipital": [88, 89, 90],
    "All but occipital": [91, 92, 93],
}

METRICS = [
    "Accuracy",
    "Balanced Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC",
]

METRIC_PATTERNS = {
    name: re.compile(rf"^{re.escape(name)}:\s*([0-9]*\.?[0-9]+)", re.MULTILINE)
    for name in METRICS
}


def parse_metrics_log(log_path: Path) -> dict[str, float]:
    text = log_path.read_text(encoding="utf-8")
    values: dict[str, float] = {}
    for metric, pattern in METRIC_PATTERNS.items():
        match = pattern.search(text)
        if match:
            values[metric] = float(match.group(1))
    return values


def collect_results(results_dir: Path) -> dict[str, dict[str, list[float]]]:
    seed_to_group = {
        seed: group for group, seeds in SEED_GROUPS.items() for seed in seeds
    }
    grouped: dict[str, dict[str, list[float]]] = {
        group: {m: [] for m in METRICS} for group in SEED_GROUPS
    }

    for folder in sorted(results_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 999999):
        if not folder.is_dir() or not folder.name.isdigit():
            continue
        seed = int(folder.name)
        group = seed_to_group.get(seed)
        if group is None:
            continue

        log_file = folder / "metrics_log.txt"
        if not log_file.exists():
            print(f"[WARN] Missing metrics_log.txt for seed {seed} in {folder}")
            continue

        parsed = parse_metrics_log(log_file)
        for m in METRICS:
            if m in parsed:
                grouped[group][m].append(parsed[m])
            else:
                print(f"[WARN] Missing '{m}' in {log_file}")

    return grouped


def print_summary_table(grouped: dict[str, dict[str, list[float]]]) -> None:
    print("\n=== Mean ± Std Across Seeds ===")
    header = f"{'Channel Group':<26} | " + " | ".join(f"{m:<15}" for m in METRICS)
    print(header)
    print("-" * len(header))
    for group, metric_map in grouped.items():
        cells = []
        for m in METRICS:
            vals = metric_map[m]
            if vals:
                cells.append(f"{np.mean(vals):.4f}±{np.std(vals):.4f}")
            else:
                cells.append("N/A            ")
        print(f"{group:<26} | " + " | ".join(cells))


def plot_accuracy_graph(grouped: dict[str, dict[str, list[float]]], out_path: Path) -> None:
    groups = list(grouped.keys())
    means = [np.mean(grouped[g]["Accuracy"]) if grouped[g]["Accuracy"] else np.nan for g in groups]
    stds = [np.std(grouped[g]["Accuracy"]) if grouped[g]["Accuracy"] else 0.0 for g in groups]

    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(11, 5.5))

    bars = ax.bar(x, means, yerr=stds, capsize=5, width=0.6, alpha=0.85, edgecolor="black")

    # Overlay individual seed points so spread across the 3 seeds is visible
    for idx, g in enumerate(groups):
        vals = grouped[g]["Accuracy"]
        if vals:
            jitter = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else [0.0]
            ax.scatter(
                np.full(len(vals), idx) + jitter,
                vals,
                color="black",
                s=22,
                zorder=4,
                label="Individual seed" if idx == 0 else "",
            )

    ax.set_title("Test Accuracy by EEG Channel Group (Mean ± Std Across Seeds)", fontsize=13)
    ax.set_ylabel("Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=28, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    if any(grouped[g]["Accuracy"] for g in groups):
        ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved accuracy graph to {out_path}")


def plot_all_measures(grouped: dict[str, dict[str, list[float]]], out_path: Path) -> None:
    groups = list(grouped.keys())
    x = np.arange(len(groups))

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), sharex=True)
    axes_flat = axes.flatten()

    for ax, metric in zip(axes_flat, METRICS):
        means = [np.mean(grouped[g][metric]) if grouped[g][metric] else np.nan for g in groups]
        stds = [np.std(grouped[g][metric]) if grouped[g][metric] else 0.0 for g in groups]

        ax.bar(x, means, yerr=stds, capsize=4, width=0.62, alpha=0.85, edgecolor="black")

        for idx, g in enumerate(groups):
            vals = grouped[g][metric]
            if vals:
                jitter = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else [0.0]
                ax.scatter(np.full(len(vals), idx) + jitter, vals, color="black", s=16, zorder=4)

        ax.set_title(metric, fontsize=11.5, fontweight="bold")
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    for ax in axes_flat[3:]:
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=30, ha="right")

    fig.suptitle("Comparison Across All Evaluation Measures by Channel Group", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved all-measures graph to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare EEG channel ablation metrics across seeds.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Path to the results directory containing seed folders (67..93).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("comparison_plots"),
        help="Directory where output graphs will be saved.",
    )
    args = parser.parse_args()

    if not args.results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {args.results_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    grouped = collect_results(args.results_dir)
    print_summary_table(grouped)
    plot_accuracy_graph(grouped, args.out_dir / "accuracy_by_channel_group.png")
    plot_all_measures(grouped, args.out_dir / "all_measures_by_channel_group.png")


if __name__ == "__main__":
    main()
