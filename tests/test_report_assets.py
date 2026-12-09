import re
from pathlib import Path


def test_latest_report_uses_versioned_local_images():
    root = Path(__file__).resolve().parents[1]
    report = root / "reports/evaluation-2026-12-06/evaluation.tex"
    paths = re.findall(
        r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", report.read_text()
    )
    assert len(paths) == 7
    for relative in paths:
        assert relative.startswith("assets/")
        assert (report.parent / relative).is_file()
