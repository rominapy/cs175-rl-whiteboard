from pathlib import Path

import pytest

from rl_whiteboard.baselines.rule_based import plan_layout
from rl_whiteboard.evaluation import evaluate_diagram, load_cases


def test_known_bst_edges_and_action_order():
    result = plan_layout([10, 5, 15, 7])
    assert result.complete
    assert result.edges == [(10, 5), (10, 15), (5, 7)]
    assert len(result.actions) == 7
    assert [a["type"] for a in result.actions] == [
        "place_node",
        "place_node",
        "connect_nodes",
        "place_node",
        "connect_nodes",
        "place_node",
        "connect_nodes",
    ]
    placed = set()
    for action in result.actions:
        if action["type"] == "place_node":
            placed.add(action["node"])
        else:
            assert {action["source"], action["target"]} <= placed


def test_obstacle_moves_ideal_root_deterministically():
    obstacles = [(3, 0), (4, 0)]
    a = plan_layout([10, 5, 15], obstacles)
    assert a == plan_layout([10, 5, 15], obstacles)
    assert a.complete
    assert a.positions[10] not in obstacles
    assert evaluate_diagram([10, 5, 15], a.positions, a.edges, obstacles)[
        "successful_completion"
    ]


def test_blocked_canvas_reports_failure_without_invalid_actions():
    result = plan_layout([10, 5, 15], [(x, y) for x in range(8) for y in range(8)])
    assert not result.complete
    assert result.failure_reason
    assert not result.actions


def test_partial_failure_keeps_only_placed_node_edges():
    result = plan_layout([2, 1, 3], [(0, 1), (0, 2), (1, 1), (1, 2)], grid_size=3)
    assert not result.complete
    assert result.positions == {2: (1, 0)}
    assert result.edges == []


def test_single_node_and_narrow_canvas():
    assert plan_layout([1], grid_size=1).complete
    assert not plan_layout([2, 1], grid_size=1).complete


@pytest.mark.parametrize(
    "sequence,obstacles", [([1, 1], []), ([1], [(8, 0)]), ([1], [(0.5, 0)])]
)
def test_bad_inputs(sequence, obstacles):
    with pytest.raises(ValueError):
        plan_layout(sequence, obstacles)


def test_fixture_layouts_without_reading_witnesses():
    cases = load_cases(
        Path(__file__).resolve().parents[1] / "fixtures/starter_cases.json"
    )
    for case in cases:
        result = plan_layout(case["insertion_sequence"], case["obstacles"])
        assert result.complete, case["id"]
        scores = evaluate_diagram(
            case["insertion_sequence"],
            result.positions,
            result.edges,
            case["obstacles"],
        )
        assert scores["successful_completion"], case["id"]
        assert scores["hierarchy_score"] == 1


def test_planned_actions_replay_in_team_environment():
    from rl_whiteboard.envs.whiteboard_env import (
        GRID,
        MAX_NODES,
        N_CELLS,
        WhiteboardEnv,
    )

    cases = load_cases(
        Path(__file__).resolve().parents[1] / "fixtures/starter_cases.json"
    )
    for case in cases:
        sequence = case["insertion_sequence"]
        if len(sequence) > MAX_NODES:
            continue
        result = plan_layout(sequence, case["obstacles"])
        env = WhiteboardEnv()
        env.reset(
            options={
                "sequence": sequence,
                "obstacles": [tuple(p) for p in case["obstacles"]],
            }
        )
        for action in result.actions:
            if action["type"] == "place_node":
                x, y = action["position"]
                encoded = y * GRID + x
            else:
                encoded = (
                    N_CELLS
                    + sequence.index(action["source"]) * MAX_NODES
                    + sequence.index(action["target"])
                )
            assert env.action_masks()[encoded]
            _, _, terminated, truncated, info = env.step(encoded)
        assert terminated and not truncated
        assert info["evaluation"]["successful_completion"]
        assert info["invalid_action_count"] == 0
        env.close()
