"""Measure a target-adjacency architectural control without training or test tuning."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rl_whiteboard.envs.whiteboard_env import WhiteboardEnv
from rl_whiteboard.evaluation import load_cases
from rl_whiteboard.evaluation.benchmark import policy_summary, rollout
from rl_whiteboard.training.masked_policy import TargetEdgePolicy


def untrained_control(cases, *, seed=175, edge_gain=0.1):
    """Seed random placement weights and manually set the connection gain.

    This is a diagnostic ablation, not PPO training. It receives target adjacency
    through the same observation as the trained policy. Only validation/train
    cases are accepted to avoid further exploratory use of the frozen test set.
    """
    if any(case["split"] not in {"train", "validation"} for case in cases):
        raise ValueError("Controls are restricted to train or validation cases")
    if not np.isfinite(edge_gain):
        raise ValueError("edge_gain must be finite")
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        env = WhiteboardEnv()
        policy = TargetEdgePolicy(
            env.observation_space, env.action_space, lr_schedule=lambda _: 0.001
        )
        env.close()
    with torch.no_grad():
        policy.edge_gain.fill_(edge_gain)

    def select(obs, mask):
        action, _ = policy.predict(obs, action_masks=mask, deterministic=True)
        return int(action)

    records = []
    for case in cases:
        record = rollout(case, select, seed=seed)
        record["id"] = case["id"]
        record["policy"] = (
            "untrained_positive_gain" if edge_gain > 0 else "untrained_gain_control"
        )
        records.append(record)
    return {
        "scope": "Untrained architecture control, not a learned PPO model",
        "seed": seed,
        "edge_gain": edge_gain,
        "summary": policy_summary(records),
        "episodes": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="fixtures/evaluation_v1.json")
    parser.add_argument(
        "--split", choices=["train", "validation"], default="validation"
    )
    parser.add_argument("--output", default="results/controls/validation.json")
    parser.add_argument("--seed", type=int, default=175)
    args = parser.parse_args()
    report = untrained_control(
        [c for c in load_cases(args.cases) if c["split"] == args.split], seed=args.seed
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
