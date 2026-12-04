from collections import Counter

import pytest

from rl_whiteboard.evaluation.cases import load_cases
from rl_whiteboard.evaluation.dataset import generate_dataset, write_dataset


def test_reproducible_balanced_splits_and_no_nonempty_pattern_leakage():
    data = generate_dataset(per_stratum=1)
    assert data == generate_dataset(per_stratum=1)
    assert len(data["cases"]) == 108
    assert Counter(c["split"] for c in data["cases"]) == {
        "train": 36,
        "validation": 36,
        "test": 36,
    }
    patterns = [
        tuple(map(tuple, c["obstacles"])) for c in data["cases"] if c["obstacles"]
    ]
    assert len(patterns) == len(set(patterns))
    sequences = [tuple(c["insertion_sequence"]) for c in data["cases"]]
    assert len(sequences) == len(set(sequences))


def test_feasibility_witnesses_and_no_overwrite(tmp_path):
    path = tmp_path / "dataset.json"
    assert len(write_dataset(path, per_stratum=1)) == 64
    assert len(load_cases(path)) == 108
    with pytest.raises(FileExistsError):
        write_dataset(path, per_stratum=1)


def test_bad_configuration():
    with pytest.raises(ValueError):
        generate_dataset(per_stratum=0)
