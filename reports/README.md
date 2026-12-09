# Evaluation reports

The [December 6 report](evaluation-2026-12-06/evaluation.pdf) scores the masked PPO checkpoint on validation and on the test split. Completion and graph accuracy are 100% on both. Layout stays near 64% because hierarchy cannot see which side a child belongs on. Talking points are in [evaluation-2026-12-06/talking-points.pdf](evaluation-2026-12-06/talking-points.pdf). The December 5 PDFs describe the earlier checkpoint.

The [December 4 evaluation writeup](evaluation-2026-12-04/Evaluation_Section_Update.docx)
contains the common-environment baseline results and limitations.

- [Results summary](evaluation-2026-12-04/validation_results/summary.csv)
- [Per-episode scores](evaluation-2026-12-04/validation_results/episodes.csv)
- [Full comparison record](evaluation-2026-12-04/validation_results/comparison.json)
- [Overall comparison plot](evaluation-2026-12-04/validation_results/plots/overall.png)
- [Matched examples and playback](evaluation-2026-12-04/validation_results/examples)

The December 4 package is historical: it contains validation baselines only,
before PPO was available. The December 6 report includes the original reported
PPO comparisons. The [December 8 reproduction archive](../reproducibility/2026-12-08/README.md)
contains a separately trained, preserved model and measured outputs; its layout
scores differ from the original report and must not be substituted silently. The measurement code revision is recorded
in the comparison JSON. Paths in the example manifest are relative to
`validation_results/`; download HTML playback files to open them offline.

## Rebuild the latest report

Install [Tectonic](https://tectonic-typesetting.github.io/) and run from the repository root:

```bash
python scripts/build_evaluation_report.py --output /tmp/cs175-report-build
```

All seven figure assets are versioned alongside the source. The compiler may
download TeX packages on its first run. The December 8 verification addendum
preserves the original tables and distinguishes the newly reproduced results.
