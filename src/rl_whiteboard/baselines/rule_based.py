"""Deterministic inorder/depth layout with greedy obstacle handling.

This standalone planner does not step a Gymnasium environment. It derives BST
connections from the insertion sequence, never from fixture layout witnesses.
"""

import argparse
import json
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path

from rl_whiteboard.evaluation import bst_edges, evaluate_diagram, load_cases


@dataclass
class LayoutResult:
    """Partial or complete diagram plus actions in node introduction order."""

    positions: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    complete: bool = False
    failure_reason: str | None = None


def plan_layout(sequence, obstacles=(), *, grid_size=8):
    """Place nodes near inorder-rank/depth targets, avoiding blocked cells.

    Greedily preserve strict global inorder column ordering and parent/child
    hierarchy. Nearest candidates use squared distance then row/column tie breaks.
    Failure means this heuristic failed, not that the canvas is infeasible.
    """
    sequence = list(sequence)
    target_edges = bst_edges(sequence)
    if (
        isinstance(grid_size, bool)
        or not isinstance(grid_size, Integral)
        or grid_size < 1
    ):
        raise ValueError("grid_size must be a positive integer")
    blocked = set()
    for point in obstacles:
        if len(point) != 2 or any(
            isinstance(v, bool) or not isinstance(v, Integral) for v in point
        ):
            raise ValueError("Obstacles must be integer coordinate pairs")
        x, y = point
        if not (0 <= x < grid_size and 0 <= y < grid_size):
            raise ValueError("Obstacles must be inside the grid")
        blocked.add((x, y))
    result = LayoutResult()
    n = len(sequence)
    if n > grid_size:
        result.failure_reason = "This heuristic requires one distinct column per node"
        return result
    parents = {child: parent for parent, child in target_edges}
    depths = {sequence[0]: 0}
    for parent, child in target_edges:
        depths[child] = depths[parent] + 1
    height = max(depths.values())
    if height >= grid_size:
        result.failure_reason = "Tree depth exceeds available rows"
        return result
    ordered = sorted(sequence)
    ranks = {value: i for i, value in enumerate(ordered)}
    # Reserve enough rows below each node for its deepest descendant.
    below = {value: 0 for value in sequence}
    for parent, child in reversed(target_edges):
        below[parent] = max(below[parent], below[child] + 1)
    y_step = min(2, (grid_size - 1) // max(1, height))
    for value in sequence:
        rank = ranks[value]
        ideal_x = (grid_size - 1) / 2 if n == 1 else rank * (grid_size - 1) / (n - 1)
        ideal_y = depths[value] * y_step
        parent = parents.get(value)
        candidates = []
        for y in range(grid_size - below[value]):
            for x in range(rank, grid_size - (n - rank - 1)):
                if (x, y) in blocked:
                    continue
                # Leave a column for every intervening key, even if unplaced.
                if any(
                    (x - px) * (rank - ranks[key]) <= 0
                    or abs(x - px) < abs(rank - ranks[key])
                    for key, (px, _) in result.positions.items()
                ):
                    continue
                if parent is not None and y <= result.positions[parent][1]:
                    continue
                candidates.append(((x - ideal_x) ** 2 + (y - ideal_y) ** 2, y, x))
        if not candidates:
            result.failure_reason = f"No greedy candidate for node {value}"
            return result
        _, y, x = min(candidates)
        result.positions[value] = (x, y)
        result.actions.append({"type": "place_node", "node": value, "position": [x, y]})
        if parent is not None:
            result.edges.append((parent, value))
            result.actions.append(
                {"type": "connect_nodes", "source": parent, "target": value}
            )
    result.complete = True
    return result


def main():
    """Run a smoke evaluation and save per-case diagrams and scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="fixtures/starter_cases.json")
    parser.add_argument("--output", default="results/rule_based")
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test", "stretch", "all"],
        default="train",
    )
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    # Rendering imports are optional for library callers of plan_layout.
    import matplotlib.pyplot as plt

    from rl_whiteboard.visualization.renderer import render_diagram

    for case in load_cases(args.cases):
        if args.split != "all" and case["split"] != args.split:
            continue
        result = plan_layout(
            case["insertion_sequence"], case["obstacles"], grid_size=case["grid_size"]
        )
        scores = evaluate_diagram(
            case["insertion_sequence"],
            result.positions,
            result.edges,
            case["obstacles"],
            grid_size=case["grid_size"],
            action_count=len(result.actions),
            invalid_action_count=0,
        )
        records.append(
            {
                "id": case["id"],
                "split": case["split"],
                "obstacles": case["obstacles"],
                "grid_size": case["grid_size"],
                "insertion_sequence": case["insertion_sequence"],
                "complete": result.complete,
                "failure_reason": result.failure_reason,
                "scores": scores,
                "positions": list(result.positions.items()),
                "edges": result.edges,
                "actions": result.actions,
            }
        )
        fig = render_diagram(
            result.positions,
            result.edges,
            case["obstacles"],
            grid_size=case["grid_size"],
            title=f"Rule-based: {case['id']}",
            output_path=output / f"{case['id']}.png",
        )
        plt.close(fig)
    report = {
        "scope": "standalone starter-fixture smoke evaluation, not environment rollout",
        "cases": records,
        "case_count": len(records),
        "successful_cases": sum(r["scores"]["successful_completion"] for r in records),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Completed {report['successful_cases']}/{len(records)} diagrams; report: {output / 'report.json'}"
    )


if __name__ == "__main__":
    main()
