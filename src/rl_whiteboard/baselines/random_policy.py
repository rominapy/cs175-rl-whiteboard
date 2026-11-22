"""Uniform random valid-action baseline, with reproducible environment rollouts."""

import argparse
import json
from importlib.metadata import version
from numbers import Integral
from pathlib import Path

import numpy as np

from rl_whiteboard.envs.whiteboard_env import GRID, MAX_NODES, WhiteboardEnv
from rl_whiteboard.evaluation import evaluate_diagram, load_cases


def choose_action(mask, rng):
    """Choose uniformly from legal candidates, using no observation or target edges."""
    candidates = np.flatnonzero(mask)
    return int(rng.choice(candidates)) if candidates.size else None


def run_episode(sequence, obstacles=(), *, seed=175):
    """Run the current WhiteboardEnv; return scores and replayable snapshots.

    Placement and connection candidates come only from the action mask. The mask
    excludes illegal actions but does not reveal which parent-child edges are
    correct. Rewards and target observations are not used for action selection.
    """
    sequence = list(sequence)
    obstacles = [tuple(point) for point in obstacles]
    # Validate inputs before the environment's fixed-size observation encoding.
    evaluate_diagram(sequence, {}, [], obstacles, grid_size=GRID)
    if not 2 <= len(sequence) <= MAX_NODES:
        raise ValueError(
            f"Current environment supports this runner for 2-{MAX_NODES} nodes"
        )
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    rng = np.random.default_rng(seed)
    env = WhiteboardEnv()
    try:
        env.reset(seed=seed, options={"sequence": sequence, "obstacles": obstacles})

        def snapshot():
            return {
                "positions": [
                    [sequence[index], list(point)] for index, point in env.nodes.items()
                ],
                "edges": [
                    [sequence[source], sequence[target]] for source, target in env.edges
                ],
            }

        trace = [snapshot()]
        actions = []
        terminated = truncated = False
        reason = None
        total_reward = 0.0
        # The bound also protects against a future environment termination bug.
        for _ in range(env.step_limit):
            action = choose_action(env.action_masks(), rng)
            if action is None:
                reason = "no_valid_action"
                break
            _, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            actions.append(action)
            trace.append(snapshot())
            if terminated or truncated:
                break
        if not terminated and not truncated and reason is None:
            reason = "runner_step_limit"
        final = trace[-1]
        scores = evaluate_diagram(
            sequence,
            dict(final["positions"]),
            final["edges"],
            obstacles,
            grid_size=GRID,
            action_count=len(actions),
            invalid_action_count=env.invalid_action_count,
        )
        return {
            "seed": seed,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "stop_reason": reason,
            "scores": scores,
            "total_reward": total_reward,
            "actions": actions,
            "snapshots": trace,
        }
    finally:
        env.close()


def summarize(episodes):
    """Keep successful and unsuccessful action counts separate."""
    scores = [record["scores"] for record in episodes]
    successes = [s for s in scores if s["successful_completion"]]
    failures = [s for s in scores if not s["successful_completion"]]

    def mean(items, key):
        return sum(item[key] for item in items) / len(items) if items else None

    return {
        "episode_count": len(scores),
        "successful_episodes": len(successes),
        "completion_rate_pct": 100 * len(successes) / len(scores) if scores else None,
        "mean_graph_accuracy_pct": mean(scores, "graph_accuracy_pct"),
        "mean_layout_quality_pct": mean(scores, "layout_quality_pct"),
        "mean_successful_action_count": mean(successes, "action_count"),
        "mean_unsuccessful_action_count": mean(failures, "action_count"),
        "invalid_action_count": sum(s["invalid_action_count"] for s in scores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="fixtures/starter_cases.json")
    parser.add_argument("--output", default="results/random")
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test", "stretch", "all"],
        default="train",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(175, 185)))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("Seeds must be distinct nonnegative integers")
    cases = [
        case
        for case in load_cases(args.cases)
        if args.split == "all" or case["split"] == args.split
    ]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records, skipped = [], []
    import matplotlib.pyplot as plt

    from rl_whiteboard.visualization.renderer import render_diagram

    for case in cases:
        if (
            case["grid_size"] != GRID
            or not 2 <= len(case["insertion_sequence"]) <= MAX_NODES
        ):
            skipped.append(
                {"id": case["id"], "reason": "unsupported grid or node count"}
            )
            continue
        for seed in args.seeds:
            record = run_episode(
                case["insertion_sequence"], case["obstacles"], seed=seed
            )
            record.update(
                {
                    "id": case["id"],
                    "split": case["split"],
                    "grid_size": case["grid_size"],
                    "insertion_sequence": case["insertion_sequence"],
                    "obstacles": case["obstacles"],
                }
            )
            records.append(record)
            if seed == args.seeds[0]:
                final = record["snapshots"][-1]
                fig = render_diagram(
                    dict(final["positions"]),
                    final["edges"],
                    case["obstacles"],
                    title=f"Random: {case['id']} (seed {seed})",
                    output_path=output / f"{case['id']}-seed-{seed}.png",
                )
                plt.close(fig)
    report = {
        "scope": "starter-fixture smoke evaluation; no final benchmark claims",
        "policy": "uniform random over valid mask; no target-edge filtering",
        "seeds": args.seeds,
        "versions": {name: version(name) for name in ["numpy", "gymnasium"]},
        "summary": summarize(records),
        "by_split": {
            split: summarize([r for r in records if r["split"] == split])
            for split in sorted({c["split"] for c in cases})
        },
        "skipped_cases": skipped,
        "episodes": records,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    print(f"Skipped {len(skipped)} unsupported cases; saved {output / 'report.json'}")


if __name__ == "__main__":
    main()
