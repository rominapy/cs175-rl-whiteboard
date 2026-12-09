"""Train PPO to draw BST diagrams and compare it with the random baseline."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_whiteboard.baselines.random_policy import run_episode, summarize
from rl_whiteboard.envs.rewards import resolve_reward_weights
from rl_whiteboard.envs.whiteboard_env import GRID, MAX_NODES, WhiteboardEnv
from rl_whiteboard.evaluation import evaluate_diagram, load_cases
from rl_whiteboard.evaluation.metrics import bst_edges
from rl_whiteboard.training.masked_policy import TargetEdgePolicy


def repo_root():
    return Path(__file__).resolve().parents[3]


def default_config_path():
    return repo_root() / "configs" / "initial_experiment.json"


def load_config(path):
    """Load the experiment file and reject a config that cannot train."""
    config = json.loads(Path(path).read_text())
    required = ("seed", "eval_seeds", "cases", "reward_weights", "ppo", "curriculum")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("Config missing keys: " + ", ".join(missing))
    for key in ("learning_rate", "n_steps", "batch_size", "gamma", "ent_coef", "net_arch"):
        if key not in config["ppo"]:
            raise ValueError(f"Config ppo missing {key}")
    if not config["curriculum"]:
        raise ValueError("Config needs at least one curriculum phase")
    for phase in config["curriculum"]:
        for key in ("name", "node_counts", "obstacles", "timesteps"):
            if key not in phase:
                raise ValueError(f"Curriculum phase missing {key}")
        phase_obstacles(phase)
    resolve_reward_weights(config["reward_weights"])
    return config


def cases_path(config):
    raw = Path(config["cases"])
    if raw.is_absolute():
        return raw
    return repo_root() / raw


def phase_obstacles(phase):
    """Return True, False, or \"any\" for a curriculum phase."""
    mode = phase["obstacles"]
    if isinstance(mode, bool) or mode == "any":
        return mode
    name = phase.get("name", "?")
    raise ValueError(
        f"Curriculum phase {name} obstacles must be true, false, or \"any\""
    )


def select_cases(cases, phase):
    """Train-split cases for one phase. Other splits are never returned."""
    counts = {int(count) for count in phase["node_counts"]}
    obstacles = phase_obstacles(phase)
    selected = []
    for case in cases:
        if case["split"] != "train":
            continue
        if case["grid_size"] != GRID:
            continue
        length = len(case["insertion_sequence"])
        if length not in counts or not 2 <= length <= MAX_NODES:
            continue
        has_obstacles = len(case["obstacles"]) > 0
        if obstacles != "any" and has_obstacles != obstacles:
            continue
        selected.append(case)
    if not selected:
        raise ValueError(f"No train cases matched phase {phase['name']}")
    return selected


def validation_cases(cases):
    return [
        case
        for case in cases
        if case["split"] == "validation"
        and case["grid_size"] == GRID
        and 2 <= len(case["insertion_sequence"]) <= MAX_NODES
    ]


def rollout_sizes(timesteps, n_steps, batch_size):
    """Keep the rollout short enough for the requested budget.

    Stable-Baselines3 requires ``batch_size`` to divide ``n_steps``.
    """
    steps = max(1, min(int(n_steps), int(timesteps)))
    batch = max(1, min(int(batch_size), steps))
    while steps % batch != 0:
        batch -= 1
    return steps, batch


class TrainCaseEnv(gym.Wrapper):
    """Sample one fixed train case on every reset."""

    def __init__(self, env, cases, seed):
        super().__init__(env)
        if not cases:
            raise ValueError("Training requires at least one case")
        self.cases = list(cases)
        self._rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        case = self.cases[int(self._rng.integers(len(self.cases)))]
        obstacles = [(int(point[0]), int(point[1])) for point in case["obstacles"]]
        return self.env.reset(
            seed=seed,
            options={
                "sequence": [int(value) for value in case["insertion_sequence"]],
                "obstacles": obstacles,
            },
        )


def _action_mask(env):
    return np.asarray(env.get_wrapper_attr("action_masks")(), dtype=bool)


def make_vec_env(cases, reward_weights, seed):
    def _init():
        env = WhiteboardEnv(reward_weights=reward_weights)
        env = TrainCaseEnv(env, cases, seed)
        env = ActionMasker(env, _action_mask)
        return Monitor(env)

    return DummyVecEnv([_init])


def package_versions():
    names = ["numpy", "gymnasium", "stable-baselines3", "sb3-contrib", "torch"]
    return {name: version(name) for name in names}


def episode_mean(rewards, window=100):
    """Trailing mean. Early episodes use however many rewards exist so far."""
    values = np.asarray(rewards, dtype=float)
    if len(values) == 0:
        return values
    window = max(1, int(window))
    totals = np.cumsum(values)
    means = np.empty(len(values), dtype=float)
    for index in range(len(values)):
        start = max(0, index + 1 - window)
        previous = totals[start - 1] if start else 0.0
        means[index] = (totals[index] - previous) / (index + 1 - start)
    return means


def save_learning_curve(rewards, path, window=100):
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    episodes = list(range(1, len(rewards) + 1))
    ax.plot(episodes, episode_mean(rewards, window))
    ax.set_xlabel("Finished episode")
    ax.set_ylabel(f"{int(window)}-episode mean reward")
    ax.set_title("PPO learning curve")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _seeds(config):
    seeds = [int(seed) for seed in config["eval_seeds"]]
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("eval_seeds must be distinct nonnegative integers")
    return seeds


def _training_seed(config):
    seed = config["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return seed


def _predict_masked(model, observation, mask):
    """Return one deterministic legal action, or None when the mask is empty."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (int(model.action_space.n),):
        raise ValueError("Action mask does not match the policy action space")
    if not mask.any():
        return None
    action, _ = model.predict(observation, action_masks=mask, deterministic=True)
    return int(np.asarray(action).reshape(-1)[0])


def rollout_ppo(model, sequence, obstacles, seed, reward_weights):
    """Deterministic masked rollout. Scoring uses the shared diagram metrics."""
    sequence = [int(value) for value in sequence]
    obstacles = [(int(point[0]), int(point[1])) for point in obstacles]
    env = WhiteboardEnv(reward_weights=reward_weights)
    try:
        obs, _ = env.reset(
            seed=seed, options={"sequence": sequence, "obstacles": obstacles}
        )
        terminated = truncated = False
        total = 0.0
        actions = []
        for _ in range(env.step_limit):
            action = _predict_masked(model, obs, env.action_masks())
            if action is None:
                break
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            actions.append(action)
            if terminated or truncated:
                break
        positions = {
            sequence[index]: (int(point[0]), int(point[1]))
            for index, point in env.nodes.items()
        }
        edges = [
            (sequence[source], sequence[target]) for source, target in env.edges
        ]
        scores = evaluate_diagram(
            sequence,
            positions,
            edges,
            obstacles,
            grid_size=GRID,
            action_count=len(actions),
            invalid_action_count=env.invalid_action_count,
        )
        return {
            "seed": seed,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "scores": scores,
            "total_reward": total,
            "actions": actions,
            "selected_edges": edges,
            "target_edges": [tuple(edge) for edge in bst_edges(sequence)],
        }
    finally:
        env.close()


def _episode_row(case, record):
    scores = record["scores"]
    return {
        "id": case["id"],
        "seed": int(record["seed"]),
        "successful_completion": bool(scores["successful_completion"]),
        "graph_accuracy_pct": float(scores["graph_accuracy_pct"]),
        "layout_quality_pct": float(scores["layout_quality_pct"]),
        "action_count": scores["action_count"],
        "invalid_action_count": scores["invalid_action_count"],
        "total_reward": float(record["total_reward"]),
        "terminated": bool(record["terminated"]),
        "truncated": bool(record["truncated"]),
    }


def compare_with_random(model, cases, seeds, reward_weights):
    """Score the reloaded policy and the random baseline on validation only."""
    held_out = validation_cases(cases)
    if not held_out:
        raise ValueError("No supported validation cases to compare")
    ppo_records = []
    random_records = []
    ppo_rows = []
    random_rows = []
    for case in held_out:
        for seed in seeds:
            ppo_record = rollout_ppo(
                model,
                case["insertion_sequence"],
                case["obstacles"],
                seed,
                reward_weights,
            )
            random_record = run_episode(
                case["insertion_sequence"], case["obstacles"], seed=seed
            )
            ppo_records.append(ppo_record)
            random_records.append(random_record)
            ppo_rows.append(_episode_row(case, ppo_record))
            random_rows.append(_episode_row(case, random_record))
    return {
        "split": "validation",
        "seeds": list(seeds),
        "cases": [case["id"] for case in held_out],
        "ppo": summarize(ppo_records),
        "random": summarize(random_records),
        "ppo_episodes": ppo_rows,
        "random_episodes": random_rows,
        "note": (
            "Validation smoke comparison. Test cases were not used for "
            "training or tuning."
        ),
    }


def _phase_plan(config, timesteps, full):
    phases = list(config["curriculum"]) if full else [config["curriculum"][0]]
    planned = []
    for phase in phases:
        steps = int(phase["timesteps"]) if full else int(timesteps)
        if steps <= 0:
            raise ValueError("Phase timesteps must be positive")
        planned.append((phase, steps))
    shortest = min(steps for _, steps in planned)
    n_steps, batch_size = rollout_sizes(
        shortest,
        int(config["ppo"]["n_steps"]),
        int(config["ppo"]["batch_size"]),
    )
    return planned, n_steps, batch_size


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def train(config, *, output_dir, model_path, timesteps=None, full=False):
    """Train on the train split, save a checkpoint, and compare on validation.

    The default run is the alpha phase only. ``full=True`` continues from
    those weights into the later curriculum phases. ``timesteps`` is the
    alpha-only budget; full runs use each phase's configured budget.
    With ``reset_num_timesteps=False``, Stable-Baselines3 treats the next
    ``learn`` call as that many additional steps.
    """
    seed = _training_seed(config)
    if not full and (timesteps is None or int(timesteps) <= 0):
        raise ValueError("Smoke timesteps must be a positive integer")
    weights = resolve_reward_weights(config["reward_weights"])
    cases = load_cases(cases_path(config))
    planned, n_steps, batch_size = _phase_plan(config, timesteps, full)
    output_dir = Path(output_dir)
    model_path = Path(model_path)
    if not model_path.suffix:
        model_path = Path(str(model_path) + ".zip")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    model = None
    active = None
    episode_rewards = []
    phases_run = []
    total_steps = 0
    ppo_settings = config["ppo"]
    for index, (phase, phase_steps) in enumerate(planned):
        selected = select_cases(cases, phase)
        vec = make_vec_env(selected, weights, seed)
        if model is None:
            widths = [int(width) for width in ppo_settings["net_arch"]]
            model = MaskablePPO(
                TargetEdgePolicy,
                vec,
                learning_rate=float(ppo_settings["learning_rate"]),
                n_steps=n_steps,
                batch_size=batch_size,
                gamma=float(ppo_settings["gamma"]),
                ent_coef=float(ppo_settings["ent_coef"]),
                seed=seed,
                device="cpu",
                verbose=0,
                policy_kwargs={"net_arch": {"pi": widths, "vf": list(widths)}},
            )
        else:
            model.set_env(vec)
            model._last_obs = None
            active.close()
        model.learn(
            total_timesteps=phase_steps,
            reset_num_timesteps=(index == 0),
        )
        monitor = vec.envs[0]
        episode_rewards.extend(
            float(reward) for reward in monitor.get_episode_rewards()
        )
        total_steps += phase_steps
        phases_run.append(
            {
                "name": phase["name"],
                "timesteps": phase_steps,
                "case_ids": [case["id"] for case in selected],
                "n_steps": n_steps,
                "batch_size": batch_size,
            }
        )
        active = vec

    model.save(str(model_path))
    active.close()
    loaded = MaskablePPO.load(str(model_path), device="cpu")
    comparison = compare_with_random(loaded, cases, _seeds(config), weights)
    curve_path = output_dir / "learning_curve.png"
    save_learning_curve(episode_rewards, curve_path)
    _write_json(output_dir / "comparison.json", comparison)
    manifest = {
        "model_sha256": file_sha256(model_path),
        "dataset_sha256": file_sha256(cases_path(config)),
        "torch_num_threads": torch.get_num_threads(),
        "seed": seed,
        "timesteps": total_steps,
        "phases": phases_run,
        "versions": package_versions(),
        "settings": config,
        "model_path": str(model_path.resolve()),
        "episode_rewards": episode_rewards,
        "learning_curve": str(curve_path.resolve()),
        "edge_gain": float(loaded.policy.edge_gain.detach().cpu().item()),
        "comparison": comparison,
    }
    _write_json(output_dir / "run.json", manifest)
    return manifest


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_model_path(config):
    return repo_root() / "models" / f"ppo_seed{_training_seed(config)}.zip"


_MODEL_CACHE = {}


def ppo_factory(seed, *, model_path=None):
    """Return a masked selector for the saved checkpoint.

    The benchmark calls this once per evaluation seed. The policy is
    deterministic, so the seed is only checked. The selector passes the
    action mask into ``predict``. An empty mask stops the episode. An illegal
    choice, if the policy still emits one, is returned unchanged so the
    evaluator can count it. The evaluator does not repair it.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    config = load_config(default_config_path())
    path = Path(model_path) if model_path is not None else default_model_path(config)
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}")
    digest = file_sha256(path)
    key = (str(path.resolve()), digest)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = MaskablePPO.load(str(path), device="cpu")
    model = _MODEL_CACHE[key]

    def selector(observation, mask):
        return _predict_masked(model, observation, mask)

    selector.policy_metadata = {
        "checkpoint_path": str(path.resolve()),
        "checkpoint_sha256": digest,
        "policy_class": type(model.policy).__name__,
        "versions": package_versions(),
        "inference": "deterministic masked inference from one checkpoint",
    }
    return selector


def evaluate_case(config, model_path, sequence, obstacles, seed):
    """Load a checkpoint and run one case. Does not train."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"No checkpoint at {model_path}")
    weights = resolve_reward_weights(config["reward_weights"])
    model = MaskablePPO.load(str(model_path), device="cpu")
    record = rollout_ppo(model, sequence, obstacles, seed, weights)
    return {
        "model_path": str(model_path.resolve()),
        "model_sha256": file_sha256(model_path),
        "seed": int(seed),
        "sequence": [int(value) for value in sequence],
        "obstacles": [[int(point[0]), int(point[1])] for point in obstacles],
        "actions": record["actions"],
        "selected_edges": [
            [int(source), int(target)] for source, target in record["selected_edges"]
        ],
        "target_edges": [
            [int(source), int(target)] for source, target in record["target_edges"]
        ],
        "policy_selected_edges": True,
        "scores": record["scores"],
        "terminated": record["terminated"],
        "truncated": record["truncated"],
        "total_reward": record["total_reward"],
        "note": (
            "Edges are recorded only when the policy emits a connection action. "
            "Target adjacency is the task specification in the observation, "
            "not an automatically drawn edge."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Alpha-only smoke length (default: smoke_timesteps from the config)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Train every curriculum phase at its configured step budget",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Load a saved model and run one case. Does not train.",
    )
    parser.add_argument(
        "--sequence",
        type=int,
        nargs="+",
        default=None,
        help="Insertion sequence for --eval-only (default: the config's empty 3-node case)",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model", type=Path, default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    seed = _training_seed(config)
    output = args.output or (repo_root() / "results" / "ppo")
    model_path = args.model or default_model_path(config)
    if args.eval_only:
        if args.full or args.timesteps is not None:
            parser.error("--eval-only does not train, so omit --full and --timesteps")
        sequence = args.sequence or list(config["initial_case"]["insertion_sequence"])
        obstacles = [] if args.sequence else list(config["initial_case"]["obstacles"])
        report = evaluate_case(config, model_path, sequence, obstacles, seed)
        print(json.dumps(report, indent=2))
        return
    timesteps = args.timesteps
    if not args.full and timesteps is None:
        timesteps = int(config.get("smoke_timesteps", 2048))
    manifest = train(
        config,
        output_dir=output,
        model_path=model_path,
        timesteps=timesteps,
        full=args.full,
    )
    print(
        json.dumps(
            {
                "model_path": manifest["model_path"],
                "timesteps": manifest["timesteps"],
                "edge_gain": manifest["edge_gain"],
                "ppo": manifest["comparison"]["ppo"],
                "random": manifest["comparison"]["random"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
