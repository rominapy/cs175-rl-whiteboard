import numpy as np
import pytest

from rl_whiteboard.baselines.random_policy import choose_action, run_episode, summarize


def test_mask_only_selection_includes_every_candidate():
    rng = np.random.default_rng(175)
    assert {choose_action([False, True, False, True], rng) for _ in range(100)} == {
        1,
        3,
    }
    assert choose_action([False, False], rng) is None


def test_reproducible_rollouts_and_snapshot_counts():
    a = run_episode([10, 5, 15], [(1, 1)], seed=175)
    assert a == run_episode([10, 5, 15], [(1, 1)], seed=175)
    assert a["actions"] != run_episode([10, 5, 15], [(1, 1)], seed=176)["actions"]
    assert a["terminated"] and not a["truncated"]
    assert len(a["actions"]) == 5
    assert len(a["snapshots"]) == len(a["actions"]) + 1
    assert a["scores"]["invalid_action_count"] == 0
    for frame in a["snapshots"]:
        cells = [tuple(point) for _, point in frame["positions"]]
        assert len(set(cells)) == len(cells)
        assert (1, 1) not in cells


def test_connections_are_not_forced_correct():
    episodes = [run_episode([10, 5, 15], seed=s) for s in range(20)]
    assert any(e["scores"]["incorrect_edges"] for e in episodes)
    assert all(e["scores"]["invalid_action_count"] == 0 for e in episodes)


def test_dead_end_records_failure_without_stepping():
    e = run_episode([10, 5, 15], [(x, y) for x in range(8) for y in range(8)])
    assert e["stop_reason"] == "no_valid_action"
    assert not e["scores"]["successful_completion"]
    assert not e["terminated"]
    assert e["scores"]["action_count"] == 0


@pytest.mark.parametrize(
    "sequence,seed", [([1], 175), (list(range(7)), 175), ([1, 1], 175), ([1, 2], -1)]
)
def test_unsupported_input_rejected(sequence, seed):
    with pytest.raises(ValueError):
        run_episode(sequence, seed=seed)


def test_summary_separates_failure_efficiency():
    rows = [
        {
            "scores": {
                "successful_completion": success,
                "action_count": count,
                "graph_accuracy_pct": 100 if success else 60,
                "layout_quality_pct": 50,
                "invalid_action_count": 0,
            }
        }
        for success, count in [(True, 5), (False, 9)]
    ]
    result = summarize(rows)
    assert result["completion_rate_pct"] == 50
    assert result["mean_successful_action_count"] == 5
    assert result["mean_unsuccessful_action_count"] == 9
    assert summarize([])["completion_rate_pct"] is None
