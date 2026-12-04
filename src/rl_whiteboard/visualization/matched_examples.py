"""Export matched final diagrams and playback for preselected benchmark cases."""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

from .playback import export_playback
from .renderer import render_diagram

# Prespecified identifiers, chosen by input strata rather than observed outcomes.
DEFAULT_IDS = [
    "validation-n3-o0-balanced-00",
    "validation-n4-o4-shuffled-00",
    "validation-n5-o8-left_chain-00",
]


def export_examples(report, case_ids, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for case_id in case_ids:
        selected = []
        for policy in report["summary"]:
            matches = [
                r
                for r in report["episodes"]
                if r["id"] == case_id and r["policy"] == policy and "snapshots" in r
            ]
            if not matches:
                raise ValueError(f"No retained trace for {case_id}/{policy}")
            selected.append(matches[0])
        case_dir = output / re.sub(r"[^a-zA-Z0-9_-]", "_", case_id)
        case_dir.mkdir(exist_ok=True)
        files = []
        for record in selected:
            policy = record["policy"]
            final = record["snapshots"][-1]
            png = case_dir / f"{policy}.png"
            fig = render_diagram(
                dict(final["positions"]),
                final["edges"],
                record["obstacles"],
                grid_size=record["grid_size"],
                title=f"{policy.replace('_', ' ')} | seed {record['seed']}",
                output_path=png,
            )
            plt.close(fig)
            playback = export_playback(
                record["snapshots"],
                case_dir / policy,
                record["obstacles"],
                grid_size=record["grid_size"],
                title=f"{case_id} | {policy}",
            )
            files.append(
                {
                    "policy": policy,
                    "seed": record["seed"],
                    "scores": record["scores"],
                    "png": str(png),
                    "gif": str(playback["gif"]),
                    "html": str(playback["html"]),
                }
            )
        fig, axes = plt.subplots(
            1,
            len(files),
            figsize=(5 * len(files), 5),
            squeeze=False,
            layout="constrained",
        )
        for ax, item in zip(axes[0], files):
            ax.imshow(plt.imread(item["png"]))
            ax.axis("off")
            s = item["scores"]
            ax.set_title(
                f"Correct: {s['successful_completion']} | graph {s['graph_accuracy_pct']:.1f}%",
                fontsize=11,
            )
        fig.suptitle(case_id, fontsize=12)
        fig.savefig(case_dir / "matched.png", dpi=180)
        plt.close(fig)
        manifest.append(
            {
                "id": case_id,
                "selection": "prespecified input stratum, first recorded seed; not outcome-selected",
                "policies": files,
            }
        )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", default="results/comparison/validation/comparison.json"
    )
    parser.add_argument("--output", default="results/comparison/validation/examples")
    parser.add_argument("--case-ids", nargs="+", default=DEFAULT_IDS)
    args = parser.parse_args()
    result = export_examples(
        json.loads(Path(args.report).read_text()), args.case_ids, args.output
    )
    print(f"Saved {len(result)} matched examples to {args.output}")


if __name__ == "__main__":
    main()
