"""Render non-speculative visual summaries from saved final predictions only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "test_case_analysis")
    args = parser.parse_args()
    cases = [case for case in json.loads((args.output_dir / "selected_cases.json").read_text(encoding="utf-8")) if case.get("available")]
    threshold = cases[0]["threshold"]
    grouped = defaultdict(list)
    for case in cases:
        grouped[case["group"]].append(case)
    fig, axes = plt.subplots(4, 2, figsize=(14, 15), sharey=True)
    axes = axes.ravel()
    colors_by_outcome = {"TP": "#1677ff", "TN": "#4d7c0f", "FP": "#dc2626", "FN": "#f59e0b"}
    for axis, (group, group_cases) in zip(axes, grouped.items()):
        labels = [case["kind"].replace("_", "\n") for case in group_cases]
        axis.bar(range(len(group_cases)), [case["probability"] for case in group_cases], color=[colors_by_outcome[case["outcome"]] for case in group_cases])
        axis.axhline(threshold, color="black", linestyle="--", linewidth=1)
        axis.set_ylim(0, 1); axis.set_title(group.replace("_", " ").title(), fontsize=10)
        axis.set_xticks(range(len(group_cases)), labels, rotation=0, fontsize=6)
        axis.set_ylabel("Final AI probability")
    for axis in axes[len(grouped):]:
        axis.remove()
    fig.suptitle(f"Selected held-out cases: final recorded probabilities (threshold {threshold:.3f})", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(args.output_dir / "selected_case_final_probabilities.png", dpi=180)
    plt.close(fig)

    with (args.output_dir / "error_summary_by_condition.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "test_degraded"]
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.bar([row["condition"] for row in rows], [100 * float(row["error_rate"]) for row in rows], color="#dc2626")
    axis.set_ylabel("Error rate (%)"); axis.set_title("Held-out error rate by degradation condition")
    axis.tick_params(axis="x", rotation=25); fig.tight_layout()
    fig.savefig(args.output_dir / "error_rate_by_condition.png", dpi=180)
    plt.close(fig)
    print("Saved final-probability and condition-error visualizations.")


if __name__ == "__main__":
    main()
