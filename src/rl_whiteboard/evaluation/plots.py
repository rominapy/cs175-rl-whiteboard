"""Plot shared benchmark results without inventing pending policy measurements."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METRICS = [
    ("completion_rate_pct", "Successful completion (%)"),
    ("mean_graph_accuracy_pct", "Graph accuracy (%)"),
    ("mean_layout_quality_pct", "Layout quality (%)"),
]
COLORS = {"random": "#64748b", "rule_based": "#2563eb", "ppo": "#15803d"}


def plot_comparison(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    groups = {
        "overall": {"All cases": report["summary"]},
        **{
            k: report["groups"][k]
            for k in ["node_count", "obstacle_count", "generation_family"]
        },
    }
    paths = []
    for group, values in groups.items():
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
        labels = list(values)
        policies = list(report["summary"])
        width = 0.75 / max(1, len(policies))
        x = np.arange(len(labels))
        for ax, (key, title) in zip(axes, METRICS):
            for i, policy in enumerate(policies):
                summaries = [values[label][policy] for label in labels]
                means = [s[key] for s in summaries]
                intervals = [s["case_bootstrap_95pct"][key] for s in summaries]
                errors = np.array(
                    [
                        [max(0, m - lo), max(0, hi - m)]
                        for m, (lo, hi) in zip(means, intervals)
                    ]
                ).T
                bars = ax.bar(
                    x + (i - (len(policies) - 1) / 2) * width,
                    means,
                    width,
                    color=COLORS.get(policy),
                    label=policy.replace("_", " "),
                    yerr=errors,
                    capsize=3,
                )
                if group == "overall":
                    ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
            ax.set_title(title, fontsize=11)
            ax.set_ylim(0, 110)
            ax.set_xticks(x, labels, rotation=20 if group == "generation_family" else 0)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel(group.replace("_", " ").title() if group != "overall" else "")
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="outside lower center",
            ncols=len(policies),
            fontsize=9,
        )
        pending = " | PPO pending" if "ppo" not in report["summary"] else ""
        fig.suptitle(
            f"{report['split'].title()} cases | Case-cluster bootstrap 95% intervals{pending}",
            fontsize=12,
        )
        for suffix in ["png", "pdf"]:
            path = output / f"{group}.{suffix}"
            fig.savefig(path, dpi=180)
            paths.append(path)
        plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", default="results/comparison/validation/comparison.json"
    )
    parser.add_argument("--output", default="results/comparison/validation/plots")
    args = parser.parse_args()
    paths = plot_comparison(json.loads(Path(args.report).read_text()), args.output)
    print(f"Saved {len(paths)} plot files to {args.output}")


if __name__ == "__main__":
    main()
