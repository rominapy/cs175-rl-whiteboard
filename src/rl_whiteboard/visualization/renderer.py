"""Render diagram snapshots without depending on the RL environment.

Coordinates are integer cell centers: (0, 0) is the top-left cell. Edges are
directed (parent, child) pairs referencing keys in ``positions``. The renderer
shows the supplied diagram, including incorrect connections or overlaps; it
does not grade or repair it. Callers own the returned figure and should close it.
"""

from collections.abc import Hashable, Iterable, Mapping
from numbers import Integral
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle


def render_diagram(
    positions: Mapping[Hashable, tuple[int, int]],
    edges: Iterable[tuple[Hashable, Hashable]],
    obstacles: Iterable[tuple[int, int]] = (),
    *,
    grid_size: int = 8,
    title: str = "BST whiteboard",
    output_path: str | Path | None = None,
) -> Figure:
    """Draw a square grid, labeled nodes, directed edges, and blocked cells.

    Node keys are displayed as labels. Inputs are not modified. Invalid grid
    coordinates or references to missing nodes raise ``ValueError``. Saving is
    optional; this function never opens a GUI window.
    """
    if isinstance(grid_size, bool) or not isinstance(grid_size, Integral):
        raise TypeError("grid_size must be a positive integer")
    if grid_size < 1:
        raise ValueError("grid_size must be a positive integer")

    def cell(value):
        try:
            x, y = value
        except (TypeError, ValueError) as exc:
            raise ValueError("Each coordinate must contain two integers") from exc
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (x, y)):
            raise ValueError("Cell coordinates must be integers")
        if not (0 <= x < grid_size and 0 <= y < grid_size):
            raise ValueError(
                f"Cell {(x, y)} is outside the {grid_size}x{grid_size} grid"
            )
        return int(x), int(y)

    nodes = {label: cell(position) for label, position in positions.items()}
    blocked = [cell(position) for position in obstacles]
    connections = list(edges)
    for source, target in connections:
        if source not in nodes or target not in nodes:
            raise ValueError(f"Edge {(source, target)} references a missing node")

    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    ax.set_facecolor("#f8fafc")
    ax.set_xlim(-0.5, grid_size - 0.5)
    ax.set_ylim(grid_size - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(grid_size))
    ax.set_yticks(range(grid_size))
    ax.set_xticks([i - 0.5 for i in range(grid_size + 1)], minor=True)
    ax.set_yticks([i - 0.5 for i in range(grid_size + 1)], minor=True)
    ax.grid(which="minor", color="#cbd5e1", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Column (x)")
    ax.set_ylabel("Row (y)")
    ax.set_title(title, fontsize=15, pad=14)

    for x, y in blocked:
        ax.add_patch(
            Rectangle(
                (x - 0.5, y - 0.5),
                1,
                1,
                facecolor="#cbd5e1",
                edgecolor="#64748b",
                hatch="///",
                zorder=2,
            )
        )
    for source, target in connections:
        ax.add_patch(
            FancyArrowPatch(
                nodes[source],
                nodes[target],
                arrowstyle="-|>",
                mutation_scale=15,
                shrinkA=18,
                shrinkB=18,
                linewidth=1.8,
                color="#475569",
                zorder=3,
            )
        )
    for label, (x, y) in nodes.items():
        ax.add_patch(
            Circle(
                (x, y),
                radius=0.29,
                facecolor="#dbeafe",
                edgecolor="#2563eb",
                linewidth=1.8,
                zorder=4,
            )
        )
        ax.text(x, y, str(label), ha="center", va="center", fontsize=11, zorder=5)

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160)
    return fig


def main():
    """Save three starter examples under results/renderer/."""
    positions = {10: (4, 1), 5: (2, 3), 15: (6, 3)}
    edges = [(10, 5), (10, 15)]
    cases = [
        ("empty", {}, [], [], "Empty 8 x 8 whiteboard"),
        ("bst", positions, edges, [], "Three-node BST"),
        (
            "bst_obstacles",
            positions,
            edges,
            [(1, 1), (2, 2)],
            "Three-node BST with obstacles",
        ),
    ]
    for name, nodes, links, blocked, title in cases:
        path = Path("results/renderer") / f"{name}.png"
        fig = render_diagram(nodes, links, blocked, title=title, output_path=path)
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
