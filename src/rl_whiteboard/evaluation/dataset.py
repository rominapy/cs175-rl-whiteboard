"""Seeded, feasible datasets independent of either baseline's decisions."""

import argparse
import hashlib
import json
import random
from collections import deque
from pathlib import Path

from .cases import load_cases
from .metrics import bst_edges


def _sequence(values, family, rng):
    if family == "left_chain":
        return values[::-1]
    if family == "right_chain":
        return values[:]
    if family == "shuffled":
        return rng.sample(values, len(values))
    queue = deque([values])
    sequence = []
    while queue:
        items = queue.popleft()
        if not items:
            continue
        middle = len(items) // 2
        sequence.append(items[middle])
        queue.extend([items[:middle], items[middle + 1 :]])
    return sequence


def generate_dataset(*, seed=1752026, per_stratum=3):
    """Return train/validation/test cases with 3-5 nodes and 0/4/8 obstacles.

    Feasibility is certified by an independently sampled inorder/depth layout.
    Obstacles are sampled outside its node cells. Edges may cross obstacles under
    the existing evaluator's node-only blocking rules. No policy is run to select
    cases. Empty obstacle sets intentionally recur; nonempty patterns never do.
    """
    if seed < 0 or per_stratum < 1:
        raise ValueError("Use a nonnegative seed and positive per_stratum")
    rng = random.Random(seed)
    cases, used_patterns, used_sequences = [], set(), set()
    for split in ["train", "validation", "test"]:
        for n in [3, 4, 5]:
            for blocked_count in [0, 4, 8]:
                for family in ["balanced", "left_chain", "right_chain", "shuffled"]:
                    for replicate in range(per_stratum):
                        for _ in range(10000):
                            values = sorted(rng.sample(range(1, 10000), n))
                            sequence = _sequence(values, family, rng)
                            if tuple(sequence) not in used_sequences:
                                break
                        else:
                            raise RuntimeError("Cannot generate a unique sequence")
                        used_sequences.add(tuple(sequence))
                        edges = bst_edges(sequence)
                        depths = {sequence[0]: 0}
                        for parent, child in edges:
                            depths[child] = depths[parent] + 1
                        height = max(depths.values())
                        spacing = rng.randint(1, min(2, 7 // height))
                        offset = rng.randint(0, 7 - height * spacing)
                        columns = sorted(rng.sample(range(8), n))
                        positions = {
                            value: (
                                columns[values.index(value)],
                                offset + depths[value] * spacing,
                            )
                            for value in sequence
                        }
                        free = [
                            (x, y)
                            for y in range(8)
                            for x in range(8)
                            if (x, y) not in positions.values()
                        ]
                        for _ in range(10000):
                            obstacles = tuple(sorted(rng.sample(free, blocked_count)))
                            if not obstacles or obstacles not in used_patterns:
                                break
                        else:
                            raise RuntimeError("Cannot generate unique obstacles")
                        if obstacles:
                            used_patterns.add(obstacles)
                        children = {value: [] for value in sequence}
                        for parent, child in edges:
                            children[parent].append(child)

                        def shape(value, children=children):
                            left = next((v for v in children[value] if v < value), None)
                            right = next(
                                (v for v in children[value] if v > value), None
                            )
                            return (
                                "("
                                + (shape(left) if left is not None else ".")
                                + (shape(right) if right is not None else ".")
                                + ")"
                            )

                        cases.append(
                            {
                                "id": f"{split}-n{n}-o{blocked_count}-{family}-{replicate:02}",
                                "split": split,
                                "grid_size": 8,
                                "node_count": n,
                                "obstacle_count": blocked_count,
                                "generation_family": family,
                                "tree_shape": shape(sequence[0]),
                                "insertion_sequence": sequence,
                                "obstacles": [list(p) for p in obstacles],
                                "witness": {
                                    "positions": [
                                        [k, list(v)] for k, v in positions.items()
                                    ],
                                    "edges": [list(e) for e in edges],
                                },
                            }
                        )
    return {
        "version": 2,
        "generator_seed": seed,
        "per_stratum": per_stratum,
        "feasibility": "distinct in-bounds node cells, no blocked node cells, correct BST and hierarchy; edge clearance is not required",
        "selection": "random witness then obstacles outside witness node cells; no policy-based filtering",
        "split_rule": "unique insertion sequences and nonempty obstacle configurations; empty boards and tree shapes may recur",
        "cases": cases,
    }


def write_dataset(path, *, seed=1752026, per_stratum=3):
    """Create a dataset once, refusing to overwrite a frozen evaluation file."""
    path = Path(path)
    payload = generate_dataset(seed=seed, per_stratum=per_stratum)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    with path.open("x") as stream:
        stream.write(text)
    load_cases(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="fixtures/evaluation_v1.json")
    parser.add_argument("--seed", type=int, default=1752026)
    parser.add_argument("--per-stratum", type=int, default=3)
    args = parser.parse_args()
    digest = write_dataset(args.output, seed=args.seed, per_stratum=args.per_stratum)
    print(f"Created {args.output}; SHA256 {digest}")


if __name__ == "__main__":
    main()
