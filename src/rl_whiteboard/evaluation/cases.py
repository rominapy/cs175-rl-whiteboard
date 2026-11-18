"""Load committed starter cases with independent layout witnesses."""

import json
from pathlib import Path

from .metrics import evaluate_diagram


def load_cases(path):
    """Validate fixtures and return their JSON records (positions use lists)."""
    payload = json.loads(Path(path).read_text())
    cases = payload["cases"]
    identifiers = set()
    obstacle_splits = {}
    for case in cases:
        if case["id"] in identifiers:
            raise ValueError("Duplicate case ID")
        identifiers.add(case["id"])
        if case["split"] not in {"train", "validation", "test", "stretch"}:
            raise ValueError("Unknown split")
        obstacles = tuple(sorted(tuple(p) for p in case["obstacles"]))
        if obstacles:
            previous = obstacle_splits.setdefault(obstacles, case["split"])
            if previous != case["split"]:
                raise ValueError("Obstacle configuration shared between splits")
        witness = case["witness"]
        result = evaluate_diagram(
            case["insertion_sequence"],
            dict(witness["positions"]),
            witness["edges"],
            case["obstacles"],
            grid_size=case["grid_size"],
        )
        if not result["successful_completion"] or result["hierarchy_score"] != 1:
            raise ValueError(f"Invalid layout witness: {case['id']}")
    return cases
