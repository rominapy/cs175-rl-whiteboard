import pytest

from rl_whiteboard.evaluation.controls import untrained_control
from rl_whiteboard.evaluation.dataset import generate_dataset


def test_untrained_target_adjacency_control_is_reproducible():
    cases = generate_dataset(per_stratum=1)["cases"][36:39]
    a = untrained_control(cases)
    assert a == untrained_control(cases)
    assert a["summary"]["completion_rate_pct"] == 100
    assert a["summary"]["invalid_action_count"] == 0
    assert a["edge_gain"] == 0.1


def test_control_refuses_exploratory_test_evaluation():
    with pytest.raises(ValueError):
        untrained_control([{"split": "test"}])
