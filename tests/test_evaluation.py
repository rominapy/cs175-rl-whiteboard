from pathlib import Path

import pytest

from rl_whiteboard.evaluation.cases import load_cases
from rl_whiteboard.evaluation.metrics import bst_edges, evaluate_diagram

SEQ = [10, 5, 15]
NODES = {10: (4, 1), 5: (2, 3), 15: (6, 3)}
EDGES = [(10, 5), (10, 15)]


def test_bst_target_generation():
    assert bst_edges([10, 5, 15, 7, 3]) == [(10, 5), (10, 15), (5, 7), (5, 3)]
    with pytest.raises(ValueError):
        bst_edges([10, 10])


def test_complete_diagram_and_action_counts():
    result = evaluate_diagram(SEQ, NODES, EDGES, action_count=7, invalid_action_count=2)
    assert result["successful_completion"]
    assert result["graph_accuracy_pct"] == 100
    assert result["layout_quality_pct"] == 100
    assert result["action_count"] == 7
    assert result["invalid_action_count"] == 2


def test_missing_node_and_dangling_edge():
    result = evaluate_diagram(SEQ, {10: (4, 1), 5: (2, 3)}, EDGES)
    assert result["graph_accuracy_pct"] == 60
    assert result["missing_nodes"] == result["missing_edges"] == 1
    assert result["dangling_edges"] == 1
    assert not result["successful_completion"]


@pytest.mark.parametrize(
    "links", [EDGES + [(5, 15)], EDGES + [(10, 5)], EDGES + [(5, 10)]]
)
def test_extras_duplicates_and_reversed_edges_fail_completion(links):
    result = evaluate_diagram(SEQ, NODES, links)
    assert result["graph_accuracy_pct"] == 100
    assert not result["successful_completion"]


@pytest.mark.parametrize(
    "nodes,obstacles,invalid",
    [
        ({10: (4, 1), 5: (2, 3), 15: (2, 3)}, [], 2),
        (NODES, [(4, 1)], 1),
        ({10: (8, 1), 5: (2, 3), 15: (6, 3)}, [], 1),
    ],
)
def test_invalid_placements(nodes, obstacles, invalid):
    result = evaluate_diagram(SEQ, nodes, EDGES, obstacles)
    assert result["invalid_placements"] == invalid
    assert not result["successful_completion"]


def test_wrong_hierarchy_can_still_be_structurally_complete():
    result = evaluate_diagram(SEQ, {10: (4, 3), 5: (6, 1), 15: (2, 1)}, EDGES)
    assert result["successful_completion"]
    assert result["hierarchy_score"] == 0


def test_crossings_include_collinear_overlap_but_exclude_shared_nodes():
    result = evaluate_diagram(
        [4, 2, 6, 1], {4: (0, 0), 2: (2, 2), 6: (0, 2), 1: (2, 0)}, [(4, 2), (6, 1)]
    )
    assert result["edge_crossings"] == 1
    collinear = evaluate_diagram(
        [4, 2, 6, 1], {4: (0, 0), 2: (3, 0), 6: (1, 0), 1: (4, 0)}, [(4, 2), (6, 1)]
    )
    assert collinear["edge_crossings"] == 1
    assert evaluate_diagram(SEQ, NODES, EDGES)["edge_crossings"] == 0


def test_empty_snapshot_is_unsuccessful():
    result = evaluate_diagram(SEQ, {}, [])
    assert result["graph_accuracy_pct"] == 0
    assert not result["successful_completion"]
    assert result["min_node_distance"] is None


def test_bad_action_counts_rejected():
    with pytest.raises(ValueError):
        evaluate_diagram(SEQ, NODES, EDGES, action_count=2, invalid_action_count=3)


def test_all_fixture_witnesses_are_valid():
    path = Path(__file__).resolve().parents[1] / "fixtures/starter_cases.json"
    cases = load_cases(path)
    assert len(cases) == 10
    assert {case["split"] for case in cases} == {
        "train",
        "validation",
        "test",
        "stretch",
    }
