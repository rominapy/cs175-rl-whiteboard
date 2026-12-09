import numpy as np
import pytest
from sb3_contrib import MaskablePPO

from rl_whiteboard.envs.whiteboard_env import (
    MAX_NODES,
    N_ACTIONS,
    OBS_SIZE,
    WhiteboardEnv,
)
from rl_whiteboard.evaluation import load_cases
from rl_whiteboard.training.masked_policy import CORRECT_EDGE_START, TargetEdgePolicy
from rl_whiteboard.training.train_ppo import (
    default_config_path,
    load_config,
    repo_root,
    select_cases,
    train,
)


def test_config_matches_the_agreed_ppo_settings():
    config = load_config(default_config_path())
    assert config["status"] == "connected_to_training"
    assert config["algorithm"] == "MaskablePPO"
    assert config["cases"] == "fixtures/evaluation_v1.json"
    assert config["seed"] == 175
    assert config["eval_seeds"] == [175, 176, 177]
    assert config["ppo"]["learning_rate"] == 0.0003
    assert config["ppo"]["n_steps"] == 512
    assert config["ppo"]["batch_size"] == 64
    assert config["ppo"]["gamma"] == 0.99
    assert config["ppo"]["ent_coef"] == 0.01
    assert config["ppo"]["net_arch"] == [128, 128]
    assert config["reward_weights"]["completion"] == 5.0
    assert [phase["name"] for phase in config["curriculum"]] == ["alpha", "beta"]
    assert [phase["obstacles"] for phase in config["curriculum"]] == ["any", "any"]
    assert [phase["timesteps"] for phase in config["curriculum"]] == [40960, 81920]
    assert config["recorded_versions"] == {
        "numpy": "2.5.5",
        "gymnasium": "1.4.0",
        "stable-baselines3": "2.9.2",
        "sb3-contrib": "2.9.2",
        "torch": "2.15.0",
    }


def test_learning_curve_uses_hundred_episode_mean():
    from rl_whiteboard.training.train_ppo import episode_mean

    rewards = list(range(1, 151))
    means = episode_mean(rewards, 100)
    assert means[0] == 1
    assert means[99] == sum(range(1, 101)) / 100
    assert means[149] == sum(range(51, 151)) / 100


def test_curriculum_uses_train_cases_only():
    cases = load_cases(repo_root() / "fixtures" / "evaluation_v1.json")
    config = load_config(default_config_path())
    alpha = select_cases(cases, config["curriculum"][0])
    beta = select_cases(cases, config["curriculum"][1])
    trained = alpha + beta
    assert len(alpha) == 36
    assert len(beta) == 108
    assert {len(case["insertion_sequence"]) for case in alpha} == {3}
    assert {len(case["insertion_sequence"]) for case in beta} == {3, 4, 5}
    assert {case["generation_family"] for case in alpha} == {
        "balanced",
        "left_chain",
        "right_chain",
        "shuffled",
    }
    assert any(len(case["obstacles"]) == 0 for case in beta)
    assert any(len(case["obstacles"]) > 0 for case in beta)
    assert all(case["split"] == "train" for case in trained)
    assert all(case["id"].startswith("train-") for case in trained)


def test_unknown_obstacle_mode_rejected():
    with pytest.raises(ValueError):
        select_cases([], {"name": "bad", "node_counts": [3], "obstacles": "sometimes"})


def test_target_edge_gain_starts_at_zero_and_respects_the_mask():
    env = WhiteboardEnv()
    policy = TargetEdgePolicy(
        env.observation_space, env.action_space, lr_schedule=lambda _progress: 1e-3
    )
    assert float(policy.edge_gain.detach()) == 0.0
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    obs[CORRECT_EDGE_START + 1 * MAX_NODES + 2] = 1.0
    policy.edge_gain.data.fill_(1.0)
    both = np.zeros(N_ACTIONS, dtype=bool)
    both[66] = True
    both[71] = True
    chosen, _ = policy.predict(obs, action_masks=both, deterministic=True)
    assert int(chosen) == 71
    lower_only = np.zeros(N_ACTIONS, dtype=bool)
    lower_only[66] = True
    only_lower, _ = policy.predict(obs, action_masks=lower_only, deterministic=True)
    assert int(only_lower) == 66


def test_tiny_train_reloads(tmp_path):
    config = load_config(default_config_path())
    config["cases"] = "fixtures/starter_cases.json"
    model_path = tmp_path / "model.zip"
    manifest = train(
        config,
        output_dir=tmp_path / "ppo",
        model_path=model_path,
        timesteps=64,
        full=False,
    )
    assert manifest["timesteps"] == 64
    assert manifest["phases"][0]["case_ids"] == ["train-balanced-3", "train-left-3"]
    assert manifest["seed"] == 175
    from rl_whiteboard.training.train_ppo import file_sha256

    assert manifest["model_sha256"] == file_sha256(model_path)
    assert len(manifest["dataset_sha256"]) == 64
    assert manifest["torch_num_threads"] > 0
    assert "stable-baselines3" in manifest["versions"]
    assert "sb3-contrib" in manifest["versions"]
    assert (tmp_path / "ppo" / "run.json").is_file()
    assert (tmp_path / "ppo" / "learning_curve.png").is_file()
    assert (tmp_path / "ppo" / "comparison.json").is_file()
    assert manifest["comparison"]["split"] == "validation"
    assert manifest["comparison"]["cases"] == ["validation-3", "validation-5"]
    assert manifest["comparison"]["ppo"]["invalid_action_count"] == 0
    loaded = MaskablePPO.load(str(model_path), device="cpu")
    assert loaded.num_timesteps == 64
    assert loaded.policy.edge_gain.shape == (1,)


def test_missing_original_is_not_silently_replaced(tmp_path):
    from rl_whiteboard.training.train_ppo import ppo_factory

    with pytest.raises(FileNotFoundError):
        ppo_factory(175, model_path=tmp_path / 'absent.zip')
