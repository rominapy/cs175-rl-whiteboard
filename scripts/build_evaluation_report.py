"""Build the latest versioned report without ignored experiment output files."""

import argparse
import shutil
import subprocess
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default=shutil.which("tectonic"))
    parser.add_argument(
        "--output", type=Path, default=root / "reports/evaluation-2026-12-06"
    )
    args = parser.parse_args()
    if not args.compiler:
        parser.error(
            "Install Tectonic or provide --compiler /absolute/path/to/tectonic"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            args.compiler,
            "--untrusted",
            "--outdir",
            str(args.output.resolve()),
            str(root / "reports/evaluation-2026-12-06/evaluation.tex"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
