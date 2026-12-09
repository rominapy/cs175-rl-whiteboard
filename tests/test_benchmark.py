import json

import pytest

from rl_whiteboard.evaluation.benchmark import rollout, run_benchmark, write_reports
from rl_whiteboard.evaluation.dataset import generate_dataset


def cases():
    return generate_dataset(per_stratum=1)["cases"][:3]


def test_common_rollouts_are_reproducible_and_witness_independent(tmp_path):
    data = cases()
    a = run_benchmark(data, [175, 176])
    for case in data:
        case["witness"] = {"do_not_read": True}
    assert a == run_benchmark(data, [175, 176])
    assert len(a["episodes"]) == 9
    assert a["summary"]["rule_based"]["episode_count"] == 3
    assert a["summary"]["random"]["episode_count"] == 6
    assert "pending" in a["ppo_status"]
    assert all(r["scores"]["invalid_action_count"] == 0 for r in a["episodes"])
    write_reports(a, tmp_path)
    assert json.loads((tmp_path / "comparison.json").read_text()) == a
    assert len((tmp_path / "episodes.csv").read_text().splitlines()) == 10


def test_generic_future_policy_hook_is_measured_not_stubbed():
    def factory(seed):
        return lambda obs, mask: None

    result = run_benchmark(cases(), [1], ppo_factory=factory)
    assert result["summary"]["ppo"]["completion_rate_pct"] == 0
    assert result["summary"]["ppo"]["episode_count"] == 3
    assert all(
        r["stop_reason"] == "policy_stopped"
        for r in result["episodes"]
        if r["policy"] == "ppo"
    )


def test_invalid_actions_are_not_repaired():
    result = rollout(cases()[0], lambda obs, mask: 88)
    assert result["truncated"]
    assert result["scores"]["invalid_action_count"] == 30
    assert not result["scores"]["successful_completion"]


def test_empty_seeds_rejected():
    with pytest.raises(ValueError):
        run_benchmark(cases(), [])


def test_matched_exports_and_plots_use_actual_report(tmp_path):
    from PIL import Image

    from rl_whiteboard.evaluation.plots import plot_comparison
    from rl_whiteboard.visualization.matched_examples import export_examples

    data = cases()[:1]
    report = run_benchmark(data, [175])
    report["split"] = "validation"
    paths = plot_comparison(report, tmp_path / "plots")
    assert len(paths) == 8
    assert all(path.stat().st_size > 0 for path in paths)
    manifest = export_examples(report, [data[0]["id"]], tmp_path / "examples")
    assert len(manifest[0]["policies"]) == 2
    for item in manifest[0]["policies"]:
        with Image.open(item["gif"]) as gif:
            assert gif.n_frames == 6
        assert item["scores"] == next(
            r["scores"] for r in report["episodes"] if r["policy"] == item["policy"]
        )


def test_checkpoint_provenance_is_preserved():
    def factory(seed):
        def selector(obs, mask):
            return None
        selector.policy_metadata={'checkpoint_sha256':'example'}
        return selector
    report=run_benchmark(cases(),[175],ppo_factory=factory)
    assert report['policy_metadata']['ppo']['checkpoint_sha256']=='example'
