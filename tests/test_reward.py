import pytest

from rl_whiteboard.envs.rewards import (
    DEFAULT_REWARD_WEIGHTS,
    resolve_reward_weights,
    reward_components,
)
from rl_whiteboard.envs.whiteboard_env import WhiteboardEnv


def _components_match_reward(reward, info):
    assert reward == pytest.approx(sum(info["reward_components"].values()))


def test_correct_sequence_pays_placement_edges_and_completion():
    env = WhiteboardEnv()
    env.reset(seed=0)
    infos = []
    for action in [10, 11, 65, 12, 66]:
        _, reward, _, _, info = env.step(action)
        _components_match_reward(reward, info)
        infos.append(info)
    assert infos[0]["reward_components"]["placement"] == 0.5
    assert infos[2]["reward_components"]["correct_edge"] == 1.0
    assert infos[4]["reward_components"]["correct_edge"] == 1.0
    assert infos[4]["reward_components"]["completion"] == 5.0
    evaluation = infos[4]["evaluation"]
    assert infos[4]["reward_components"]["layout"] == pytest.approx(
        evaluation["layout_quality_pct"] / 100
    )
    assert infos[0]["reward_components"]["completion"] == 0.0
    assert env.step_count == 5


def test_obstacle_placement_is_a_negative_invalid_component():
    env = WhiteboardEnv()
    env.reset(seed=0, options={"sequence": [10, 5, 15], "obstacles": [(2, 1)]})
    _, reward, _, _, info = env.step(10)
    assert info["reward_components"]["invalid"] == -0.2
    assert info["reward_components"]["placement"] == 0.0
    _components_match_reward(reward, info)


def test_wrong_legal_edge_is_negative_and_does_not_finish():
    env = WhiteboardEnv()
    env.reset(seed=0)
    env.step(10)
    env.step(11)
    _, reward, terminated, truncated, info = env.step(69)
    assert info["reward_components"]["incorrect_edge"] == -0.5
    assert info["reward_components"]["completion"] == 0.0
    _components_match_reward(reward, info)
    assert not terminated
    assert not truncated


def test_timeout_without_success_pays_timeout_penalty():
    env = WhiteboardEnv()
    env.reset(seed=0)
    info = {}
    for _ in range(env.step_limit):
        _, _, _, truncated, info = env.step(70)
    assert truncated
    assert info["reward_components"]["invalid"] == -0.2
    assert info["reward_components"]["timeout"] == -1.0
    assert info["reward_components"]["completion"] == 0.0


def test_custom_weights_override_defaults():
    env = WhiteboardEnv(reward_weights={"valid_placement": 2.0})
    env.reset(seed=0)
    _, reward, _, _, info = env.step(10)
    assert info["reward_components"]["placement"] == 2.0
    _components_match_reward(reward, info)
    with pytest.raises(ValueError):
        resolve_reward_weights({"not_a_weight": 1.0})


def test_successful_terminal_step_does_not_also_time_out():
    components = reward_components(
        "correct_edge",
        {"layout_quality_pct": 50.0, "successful_completion": True},
        True,
        DEFAULT_REWARD_WEIGHTS,
    )
    assert components["completion"] == 5.0
    assert components["timeout"] == 0.0
    assert components["layout"] == pytest.approx(0.5)
