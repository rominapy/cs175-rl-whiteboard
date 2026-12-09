"""Compare policies through one environment, scoring and trace protocol."""

import argparse
import csv
import hashlib
import importlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np

from rl_whiteboard.baselines.random_policy import choose_action, summarize
from rl_whiteboard.baselines.rule_based import plan_layout
from rl_whiteboard.envs.whiteboard_env import GRID, MAX_NODES, N_CELLS, WhiteboardEnv
from rl_whiteboard.evaluation.cases import load_cases
from rl_whiteboard.evaluation.metrics import evaluate_diagram


def rollout(case, selector, *, seed=175, env_factory=WhiteboardEnv):
    """selector(observation, valid_mask) returns an action ID or None to stop.

    No policy receives fixture witnesses. All policies use the same step limit,
    scoring, validity rules and final-state snapshot recording. Invalid proposed
    actions are stepped as-is; the evaluator never silently repairs a policy.
    """
    sequence = case["insertion_sequence"]
    if case["grid_size"] != GRID or not 2 <= len(sequence) <= MAX_NODES:
        raise ValueError("Unsupported case grid or node count")
    obstacles = [tuple(p) for p in case["obstacles"]]
    env = env_factory()
    try:
        obs, _ = env.reset(
            seed=seed, options={"sequence": list(sequence), "obstacles": obstacles}
        )

        def snapshot():
            return {
                "positions": [[sequence[k], list(v)] for k, v in env.nodes.items()],
                "edges": [[sequence[a], sequence[b]] for a, b in env.edges],
            }

        snapshots = [snapshot()]
        actions = []
        total_reward = 0.0
        terminated = truncated = False
        stop = None
        for _ in range(env.step_limit):
            mask = env.action_masks()
            if not np.any(mask):
                stop = "no_valid_action"
                break
            action = selector(obs.copy(), mask.copy())
            if action is None:
                stop = "policy_stopped"
                break
            if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
                raise TypeError("Policy must return an integer action ID or None")
            obs, reward, terminated, truncated, _ = env.step(int(action))
            actions.append(int(action))
            total_reward += float(reward)
            snapshots.append(snapshot())
            if terminated or truncated:
                break
        if not terminated and not truncated and stop is None:
            stop = "runner_step_limit"
        final = snapshots[-1]
        scores = evaluate_diagram(
            sequence,
            dict(final["positions"]),
            final["edges"],
            obstacles,
            grid_size=GRID,
            action_count=len(actions),
            invalid_action_count=env.invalid_action_count,
        )
        # An early-stopped policy cannot claim successful episode completion.
        scores["successful_completion"] = bool(
            scores["successful_completion"] and terminated
        )
        return {
            "seed": int(seed),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "stop_reason": stop,
            "scores": scores,
            "actions": actions,
            "snapshots": snapshots,
            "total_reward": total_reward,
        }
    finally:
        env.close()


def rule_selector(case):
    """Plan from inputs only and translate drawing commands into env action IDs."""
    sequence = case["insertion_sequence"]
    plan = plan_layout(sequence, case["obstacles"], grid_size=case["grid_size"])
    encoded = []
    for action in plan.actions:
        if action["type"] == "place_node":
            x, y = action["position"]
            encoded.append(y * GRID + x)
        else:
            encoded.append(
                N_CELLS
                + sequence.index(action["source"]) * MAX_NODES
                + sequence.index(action["target"])
            )
    iterator = iter(encoded)
    return lambda obs, mask: next(iterator, None)


def policy_summary(records):
    """Case-balanced means plus case-cluster bootstrap intervals.

    Random seeds repeat within cases and do not create independent test cases.
    Resample cases (not individual episodes) for descriptive 95% intervals.
    Deterministic policy repeats are also averaged within each case first.
    """
    summary = summarize(records)
    case_ids = sorted({r["id"] for r in records})
    summary["case_count"] = len(case_ids)
    by_case = []
    for case_id in case_ids:
        subset = [r for r in records if r["id"] == case_id]
        by_case.append(
            [
                np.mean([100 * r["scores"]["successful_completion"] for r in subset]),
                np.mean([r["scores"]["graph_accuracy_pct"] for r in subset]),
                np.mean([r["scores"]["layout_quality_pct"] for r in subset]),
            ]
        )
    if by_case:
        data = np.array(by_case)
        rng = np.random.default_rng(175)
        means = data[rng.integers(0, len(data), (1000, len(data)))].mean(axis=1)
        summary["case_bootstrap_95pct"] = {
            key: [float(v) for v in np.percentile(means[:, i], [2.5, 97.5])]
            for i, key in enumerate(
                [
                    "completion_rate_pct",
                    "mean_graph_accuracy_pct",
                    "mean_layout_quality_pct",
                ]
            )
        }
    else:
        summary["case_bootstrap_95pct"] = {}
    return summary


def run_benchmark(cases, seeds, *, ppo_factory=None):
    """ppo_factory(seed) returns selector(obs, mask); None leaves PPO pending."""
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds)
    ):
        raise ValueError("Use distinct nonnegative integer seeds")
    episodes = []
    skipped = []
    policy_metadata = {}
    for case in cases:
        if (
            case["grid_size"] != GRID
            or not 2 <= len(case["insertion_sequence"]) <= MAX_NODES
        ):
            skipped.append(
                {"id": case["id"], "reason": "unsupported grid or node count"}
            )
            continue
        policies = ["random", "rule_based"] + (["ppo"] if ppo_factory else [])
        for policy in policies:
            # Deterministic baseline needs one run, not duplicated seed trials.
            for seed in seeds[:1] if policy == "rule_based" else seeds:
                if policy == "random":
                    rng = np.random.default_rng(seed)
                    selector = lambda obs, mask, rng=rng: choose_action(mask, rng)
                elif policy == "rule_based":
                    selector = rule_selector(case)
                else:
                    selector = ppo_factory(seed)
                    metadata = getattr(selector, "policy_metadata", None)
                    if metadata is not None:
                        if policy in policy_metadata and policy_metadata[policy] != metadata:
                            raise ValueError("Policy checkpoint metadata changed during evaluation")
                        policy_metadata[policy] = metadata
                record = rollout(case, selector, seed=seed)
                record.update({k: v for k, v in case.items() if k != "witness"})
                record["policy"] = policy
                if seed != seeds[0]:
                    del record["snapshots"]
                episodes.append(record)
    policies = sorted({r["policy"] for r in episodes})
    groups = {}
    for key in ["node_count", "obstacle_count", "generation_family", "split"]:
        groups[key] = {
            str(value): {
                p: policy_summary(
                    [r for r in episodes if r.get(key) == value and r["policy"] == p]
                )
                for p in policies
            }
            for value in sorted({c[key] for c in cases if key in c})
        }
    return {
        "policy_metadata": policy_metadata,
        "ppo_status": "included via supplied factory"
        if ppo_factory
        else "pending checkpoint and policy adapter; no PPO measurements",
        "seeds": list(seeds),
        "summary": {
            p: policy_summary([r for r in episodes if r["policy"] == p])
            for p in policies
        },
        "groups": groups,
        "skipped_cases": skipped,
        "episodes": episodes,
        "uncertainty": "1000 case-cluster bootstrap resamples, RNG seed 175; descriptive for this generated distribution, not training-seed uncertainty",
        "trace_rule": "initial and post-action snapshots retained for first seed of each case and policy",
    }


def write_reports(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    fields = [
        "policy",
        "id",
        "split",
        "node_count",
        "obstacle_count",
        "generation_family",
        "seed",
        "terminated",
        "truncated",
        "stop_reason",
    ]
    scores = list(report["episodes"][0]["scores"]) if report["episodes"] else []
    with (output / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields + scores)
        writer.writeheader()
        for record in report["episodes"]:
            writer.writerow(
                {**{key: record.get(key) for key in fields}, **record["scores"]}
            )
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "policy",
                "cases",
                "episodes",
                "completion_pct",
                "graph_accuracy_pct",
                "layout_pct",
                "invalid_actions",
            ]
        )
        for policy, s in report["summary"].items():
            writer.writerow(
                [
                    policy,
                    s["case_count"],
                    s["episode_count"],
                    s["completion_rate_pct"],
                    s["mean_graph_accuracy_pct"],
                    s["mean_layout_quality_pct"],
                    s["invalid_action_count"],
                ]
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="fixtures/evaluation_v1.json")
    parser.add_argument(
        "--split", choices=["train", "validation", "test"], default="validation"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[175, 176, 177, 178, 179]
    )
    parser.add_argument("--output", default="results/comparison/validation")
    parser.add_argument(
        "--ppo-factory",
        help="Optional module:function returning a selector for a loaded PPO model; no training is performed",
    )
    parser.add_argument("--ppo-checkpoint", help="Pass this path as model_path to the PPO factory")
    parser.add_argument("--expected-model-sha256", help="Refuse evaluation if the supplied checkpoint hash differs")
    args = parser.parse_args()
    if args.ppo_checkpoint and not args.ppo_factory:
        parser.error("--ppo-checkpoint requires --ppo-factory")
    if args.expected_model_sha256:
        if not args.ppo_checkpoint:
            parser.error("--expected-model-sha256 requires --ppo-checkpoint")
        digest = hashlib.sha256(Path(args.ppo_checkpoint).read_bytes()).hexdigest()
        if digest.lower() != args.expected_model_sha256.lower():
            parser.error("Checkpoint SHA256 does not match the expected model")
    factory = None
    if args.ppo_factory:
        module, name = args.ppo_factory.split(":", 1)
        factory = getattr(importlib.import_module(module), name)
        if args.ppo_checkpoint:
            original_factory = factory
            factory = lambda seed: original_factory(seed, model_path=args.ppo_checkpoint)
    cases = [c for c in load_cases(args.cases) if c["split"] == args.split]
    if not cases:
        parser.error("No cases selected")
    report = run_benchmark(cases, args.seeds, ppo_factory=factory)
    report.update(
        {
            "dataset_sha256": hashlib.sha256(Path(args.cases).read_bytes()).hexdigest(),
            "dataset_path": args.cases,
            "split": args.split,
            "code_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "working_tree_dirty": bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], text=True
                ).strip()
            ),
            "versions": {
                name: version(name)
                for name in ["numpy", "gymnasium", "stable-baselines3"]
            },
            "command_config": vars(args),
        }
    )
    write_reports(report, args.output)
    print(json.dumps(report["summary"], indent=2))
    print(report["ppo_status"])


if __name__ == "__main__":
    main()
