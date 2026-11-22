import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from PIL import Image

from rl_whiteboard.baselines.random_policy import run_episode
from rl_whiteboard.baselines.rule_based import plan_layout
from rl_whiteboard.visualization.playback import export_playback, snapshots_from_actions


def test_rule_based_replay_matches_final_diagram():
    result = plan_layout([10, 5, 15])
    trace = snapshots_from_actions(result.actions)
    assert len(trace) == len(result.actions) + 1
    assert trace[0] == {"positions": [], "edges": []}
    assert dict(trace[-1]["positions"]) == {
        k: list(v) for k, v in result.positions.items()
    }
    assert trace[-1]["edges"] == [list(e) for e in result.edges]
    assert trace[1]["edges"] == []
    assert len(trace[1]["positions"]) == 1


def test_bad_action_reference_rejected():
    with pytest.raises(ValueError):
        snapshots_from_actions([{"type": "connect_nodes", "source": 10, "target": 5}])


def test_random_trace_export_survives_json_roundtrip(tmp_path):
    episode = json.loads(json.dumps(run_episode([10, 5, 15], seed=175)))
    before = plt.get_fignums()
    result = export_playback(
        episode["snapshots"],
        tmp_path / "nested" / "demo",
        title="Test </script><script>bad()</script>",
        frame_duration_ms=100,
    )
    assert plt.get_fignums() == before
    with Image.open(result["gif"]) as gif:
        assert gif.n_frames == len(episode["snapshots"]) == 6
        assert gif.info["loop"] == 0
        assert gif.info["duration"] == 100
        gif.seek(gif.n_frames - 1)
        assert gif.info["duration"] == 200
    document = result["html"].read_text()
    assert "<script>bad()" not in document
    assert "&lt;script&gt;bad()" in document
    assert "__FRAMES__" not in document


def test_unchanged_snapshot_frames_are_retained(tmp_path):
    snapshots = [{"positions": [], "edges": []}] * 2
    result = export_playback(snapshots, tmp_path / "repeated")
    with Image.open(result["gif"]) as gif:
        assert gif.n_frames == 2


def test_initial_snapshot_only_supported(tmp_path):
    result = export_playback(snapshots_from_actions([]), tmp_path / "initial")
    with Image.open(result["gif"]) as gif:
        assert gif.n_frames == 1


@pytest.mark.parametrize(
    "snapshots,duration", [([], 700), ([{"positions": [], "edges": []}], 0)]
)
def test_invalid_export_request_rejected(tmp_path, snapshots, duration):
    with pytest.raises(ValueError):
        export_playback(snapshots, tmp_path / "invalid", frame_duration_ms=duration)
