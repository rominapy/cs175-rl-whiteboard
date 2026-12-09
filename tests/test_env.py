import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from rl_whiteboard.envs.whiteboard_env import (
    N_ACTIONS,
    N_CELLS,
    WhiteboardEnv,
)


def make_env(options=None):
    env = WhiteboardEnv()
    env.reset(seed=0, options=options)
    return env


def test_check_env_passes():
    check_env(WhiteboardEnv(), warn=True)


def test_reset_is_deterministic_with_seed():
    env = WhiteboardEnv()
    obs1, _ = env.reset(seed=0)
    edges1 = list(env.correct_edges)
    obs2, _ = env.reset(seed=0)
    assert np.array_equal(obs1, obs2)
    assert edges1 == env.correct_edges


def test_reset_observation_matches_space():
    env = make_env()
    obs, _ = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    assert obs.dtype == np.float32
    assert obs.shape == env.observation_space.shape


def test_reset_builds_target_edges_as_slots():
    env = make_env()
    assert env.insertion_sequence == [10, 5, 15]
    assert sorted(env.correct_edges) == [(0, 1), (0, 2)]


def test_reset_clears_previous_episode():
    env = make_env()
    env.step(10)
    env.step(11)
    env.step(65)
    env.reset(seed=0)
    assert env.nodes == {}
    assert env.edges == []
    assert env.stage == 0
    assert env.next_node == 0
    assert env.step_count == 0
    assert env.invalid_action_count == 0


def test_root_placement():
    env = make_env()
    env.step(10)
    assert env.nodes == {0: (2, 1)}
    assert env.stage == 0
    assert env.next_node == 1
    assert env.invalid_action_count == 0


def test_second_node_moves_to_connecting_stage():
    env = make_env()
    env.step(10)
    env.step(11)
    assert env.nodes == {0: (2, 1), 1: (3, 1)}
    assert env.stage == 1
    assert env.next_node == 1


def test_correct_connection_is_recorded():
    env = make_env()
    env.step(10)
    env.step(11)
    env.step(65)
    assert env.edges == [(0, 1)]
    assert env.stage == 0
    assert env.next_node == 2
    assert env.invalid_action_count == 0


def test_connections_are_chosen_not_applied_automatically():
    env = make_env()
    assert env.correct_edges
    assert env.edges == []
    env.step(10)
    env.step(11)
    assert env.stage == 1
    assert env.edges == []
    env.step(65)
    assert env.edges == [(0, 1)]
    assert set(env.edges) != set(env.correct_edges)


def test_wrong_but_legal_connection_continues_episode():
    env = make_env()
    env.step(10)
    env.step(11)
    _, _, terminated, truncated, info = env.step(69)  # connect 1 -> 0 (wrong parent)
    assert env.edges == [(1, 0)]
    assert info["invalid_action_count"] == 0
    assert not terminated
    assert not truncated


def test_obstacle_blocks_placement():
    env = make_env({"sequence": [10, 5, 15], "obstacles": [(2, 1)]})
    _, _, _, _, info = env.step(10)
    assert info["invalid_action_count"] == 1
    assert env.nodes == {}


def test_occupied_cell_is_invalid():
    env = make_env()
    env.step(10)
    _, _, _, _, info = env.step(10)
    assert info["invalid_action_count"] == 1
    assert env.nodes == {0: (2, 1)}


def test_connection_during_placing_stage_is_invalid():
    env = make_env()
    _, _, _, _, info = env.step(65)
    assert info["invalid_action_count"] == 1
    assert env.edges == []


def test_placement_during_connecting_stage_is_invalid():
    env = make_env()
    env.step(10)
    env.step(11)
    _, _, _, _, info = env.step(12)
    assert info["invalid_action_count"] == 1
    assert 2 not in env.nodes


def test_self_loop_is_invalid():
    env = make_env()
    env.step(10)
    env.step(11)
    _, _, _, _, info = env.step(64)
    assert info["invalid_action_count"] == 1
    assert env.edges == []


def test_connecting_unplaced_node_is_invalid():
    env = make_env()
    env.step(10)
    env.step(11)
    _, _, _, _, info = env.step(66)  # node 2 is not placed yet
    assert info["invalid_action_count"] == 1
    assert env.edges == []


def test_duplicate_edge_is_invalid():
    env = make_env()
    for a in [10, 11, 65, 12]:
        env.step(a)
    _, _, _, _, info = env.step(65)  # 0 -> 1 already exists
    assert info["invalid_action_count"] == 1
    assert env.edges == [(0, 1)]


def test_termination_only_after_last_connection():
    env = make_env()
    results = []
    for a in [10, 11, 65, 12, 66]:
        _, _, terminated, _, _ = env.step(a)
        results.append(terminated)
    assert results == [False, False, False, False, True]


def test_correct_episode_matches_target_edges():
    env = make_env()
    for a in [10, 11, 65, 12, 66]:
        obs, _, _, _, _ = env.step(a)
        assert env.observation_space.contains(obs)
    assert sorted(env.edges) == sorted(env.correct_edges)


def test_single_node_tree_terminates_on_root():
    env = make_env({"sequence": [10]})
    _, _, terminated, _, _ = env.step(10)
    assert terminated


def test_timeout_truncates_at_step_limit():
    env = make_env()
    for _ in range(env.step_limit - 1):
        _, _, _, truncated, _ = env.step(70)  # invalid while placing
        assert not truncated
    _, _, _, truncated, _ = env.step(70)
    assert truncated


def test_mask_on_empty_board():
    env = make_env()
    mask = env.action_masks()
    assert mask.shape == (N_ACTIONS,)
    assert mask.dtype == bool
    assert mask[:N_CELLS].all()
    assert not mask[N_CELLS:].any()


def test_mask_excludes_obstacles_and_nodes():
    env = make_env({"sequence": [10, 5, 15], "obstacles": [(0, 0)]})
    assert not env.action_masks()[0]
    env.step(10)
    assert not env.action_masks()[10]


def test_mask_in_connecting_stage():
    env = make_env()
    env.step(10)
    env.step(11)
    legal = np.flatnonzero(env.action_masks())
    assert list(legal) == [65, 69]


def test_mask_empty_after_episode_ends():
    env = make_env()
    for a in [10, 11, 65, 12, 66]:
        env.step(a)
    assert not env.action_masks().any()


def test_masked_random_play_never_invalid():
    rng = np.random.default_rng(0)
    env = WhiteboardEnv()
    sequences = [[10, 5, 15], [10, 5, 15, 3], [10, 5, 15, 3, 20], [1, 2, 3, 4, 5]]
    for episode in range(100):
        env.reset(seed=episode, options={"sequence": sequences[episode % len(sequences)]})
        done = False
        while not done:
            legal = np.flatnonzero(env.action_masks())
            _, _, terminated, truncated, info = env.step(int(rng.choice(legal)))
            done = terminated or truncated
        assert terminated and not truncated
        assert info["invalid_action_count"] == 0

def test_duplicate_keys_rejected():
    env = WhiteboardEnv()
    with pytest.raises(ValueError):
        env.reset(options={"sequence": [10, 5, 10]})

@pytest.mark.parametrize('obstacles', [[[0, 0]], [(0, 0)], np.array([[0, 0]])])
def test_json_and_tuple_obstacles_have_identical_semantics(obstacles):
    env = WhiteboardEnv()
    obs, _ = env.reset(options={'sequence': [10, 5, 15], 'obstacles': obstacles})
    assert obs[0] == 0.5
    assert not env.action_masks()[0]
    _, reward, _, _, info = env.step(0)
    assert not env.nodes
    assert info['invalid_action_count'] == 1
    assert reward == pytest.approx(-0.2)


@pytest.mark.parametrize('obstacles', [[[8, 0]], [[-1, 0]], [[0.5, 0]], [[True, 0]], [[0]], [None]])
def test_bad_obstacles_rejected_before_encoding(obstacles):
    with pytest.raises(ValueError):
        WhiteboardEnv().reset(options={'obstacles': obstacles})


def test_reset_copies_inputs_and_limits_node_count():
    sequence = [10, 5, 15]
    obstacles = [[0, 0]]
    env = WhiteboardEnv()
    env.reset(options={'sequence': sequence, 'obstacles': obstacles})
    sequence[0] = 100
    obstacles[0][0] = 7
    assert env.insertion_sequence == [10, 5, 15]
    assert env.obstacles == [(0, 0)]
    with pytest.raises(ValueError):
        env.reset(options={'sequence': [1, 2, 3, 4, 5, 6]})
