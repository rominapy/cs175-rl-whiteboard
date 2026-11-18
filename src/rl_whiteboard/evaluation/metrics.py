"""Environment-independent scoring of integer-grid diagram snapshots."""

from collections import Counter
from itertools import combinations
from math import hypot
from numbers import Integral


def bst_edges(sequence):
    """Return directed BST edges for unique integer keys in insertion order."""
    values = list(sequence)
    if not values or any(
        isinstance(v, bool) or not isinstance(v, Integral) for v in values
    ):
        raise ValueError("Use a nonempty insertion sequence of unique integers")
    if len(set(values)) != len(values):
        raise ValueError("Duplicate BST keys are not supported")
    children = {v: {} for v in values}
    edges = []
    for value in values[1:]:
        parent = values[0]
        while True:
            side = "left" if value < parent else "right"
            if side not in children[parent]:
                children[parent][side] = value
                edges.append((parent, value))
                break
            parent = children[parent][side]
    return edges


def _orientation(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _intersects(a, b, c, d):
    """Include collinear overlap and touching for unrelated edges."""
    o1, o2 = _orientation(a, b, c), _orientation(a, b, d)
    o3, o4 = _orientation(c, d, a), _orientation(c, d, b)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True

    def on(p, q, r):
        return min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[
            1
        ] <= max(p[1], q[1])

    return any(
        (o == 0 and on(p, q, r))
        for o, p, q, r in [(o1, a, b, c), (o2, a, b, d), (o3, c, d, a), (o4, c, d, b)]
    )


def evaluate_diagram(
    sequence,
    positions,
    edges,
    obstacles=(),
    *,
    grid_size=8,
    action_count=None,
    invalid_action_count=None,
):
    """Score a snapshot; see docs/evaluation.md for definitions and limitations.

    ``positions`` maps integer BST keys to (column, row). Graph accuracy measures
    required-item recall; completion additionally rejects extras and bad placement.
    No environment, PPO, or renderer imports are required.
    """
    sequence = list(sequence)
    required_edges = set(bst_edges(sequence))
    required_nodes = set(sequence)
    if (
        isinstance(grid_size, bool)
        or not isinstance(grid_size, Integral)
        or grid_size < 1
    ):
        raise ValueError("grid_size must be a positive integer")
    for count in (action_count, invalid_action_count):
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, Integral) or count < 0
        ):
            raise ValueError("Action counts must be nonnegative integers or None")
    if (
        action_count is not None
        and invalid_action_count is not None
        and invalid_action_count > action_count
    ):
        raise ValueError("Invalid actions cannot exceed total actions")

    def coordinate(point):
        if len(point) != 2 or any(
            isinstance(v, bool) or not isinstance(v, Integral) for v in point
        ):
            raise ValueError("Coordinates must be pairs of integers")
        return tuple(point)

    nodes = {key: coordinate(point) for key, point in positions.items()}
    blocked = {coordinate(point) for point in obstacles}
    if any(not (0 <= x < grid_size and 0 <= y < grid_size) for x, y in blocked):
        raise ValueError("Obstacles must be on the grid")
    links = [tuple(edge) for edge in edges]
    if any(len(edge) != 2 for edge in links):
        raise ValueError("Edges must be (parent, child) pairs")
    unique = set(links)
    drawable = {edge for edge in unique if all(v in nodes for v in edge)}
    correct = required_edges & drawable
    counts = Counter(nodes.values())
    invalid_nodes = sum(
        not (0 <= x < grid_size and 0 <= y < grid_size)
        or (x, y) in blocked
        or counts[(x, y)] > 1
        for x, y in nodes.values()
    )
    present = required_nodes & nodes.keys()
    accuracy = (
        100
        * (len(present) + len(correct))
        / (len(required_nodes) + len(required_edges))
    )
    duplicates = len(links) - len(unique)
    extra_edges = len(unique - required_edges)
    extra_nodes = len(nodes.keys() - required_nodes)
    success = (
        present == required_nodes
        and correct == required_edges
        and not (invalid_nodes or duplicates or extra_edges or extra_nodes)
    )
    hierarchy = sum(
        nodes[child][1] > nodes[parent][1]
        and (
            nodes[child][0] < nodes[parent][0]
            if child < parent
            else nodes[child][0] > nodes[parent][0]
        )
        for parent, child in correct
    ) / max(1, len(required_edges))
    distances = [
        hypot(a[0] - b[0], a[1] - b[1]) for a, b in combinations(nodes.values(), 2)
    ]
    spacing = min(1.0, min(distances) / 2) if distances else 0.0
    eligible = [
        (a, b) for a, b in combinations(sorted(drawable), 2) if not set(a) & set(b)
    ]
    crossings = sum(
        _intersects(nodes[a[0]], nodes[a[1]], nodes[b[0]], nodes[b[1]])
        for a, b in eligible
    )
    crossing_score = 1 - crossings / len(eligible) if eligible else 1.0
    layout = 100 * (spacing + hierarchy + crossing_score) / 3
    return {
        "graph_accuracy_pct": accuracy,
        "successful_completion": bool(success),
        "missing_nodes": len(required_nodes - nodes.keys()),
        "missing_edges": len(required_edges - correct),
        "extra_nodes": extra_nodes,
        "incorrect_edges": extra_edges,
        "duplicate_edges": duplicates,
        "invalid_placements": invalid_nodes,
        "dangling_edges": len(unique - drawable),
        "min_node_distance": min(distances) if distances else None,
        "spacing_score": spacing,
        "hierarchy_score": hierarchy,
        "edge_crossings": crossings,
        "crossing_score": crossing_score,
        "layout_quality_pct": layout,
        "action_count": action_count,
        "invalid_action_count": invalid_action_count,
    }
