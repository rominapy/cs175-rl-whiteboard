# December 8 independent reproduction

This archive is a newly trained reproduction of the documented method. It is
**not** the original December 6 checkpoint. The original model with SHA256
`2bbc660302ca6210c4ebd0f97066bac59758270d88f329e47adbb076a853bef4`
was unavailable during the audit and cannot be recovered from the PDF or plots.
Obtain that exact file and original raw outputs from the person who ran it to
verify the original table; do not rename this reproduction to imply it is that file.

The preserved `reproduction.zip` has SHA256
`bfa706275809384b0e57938c81c4ed8b5e266fe459ca078921463a66ba3c1e87`.
It was trained on the same train split for 122,880 steps, seed 175, with
`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` on CPU. It completed 19,920 training
episodes, mean reward 6.350944, learned edge gain 4.800555. Package versions and
training settings are in `training_run.json`. Paths in that historical manifest
identify the audit machine; use the relative paths and commands here for replay.

| Layout quality | Original reported | Preserved reproduction |
| --- | ---: | ---: |
| Validation | 63.49% | 68.51% |
| Test | 64.77% | 67.80% |

Both have reported/reproduced 100% graph completion, but the original layout
numbers were not exactly reproduced. Runtime/numerical differences are possible;
the missing original weights and logs are needed to resolve the discrepancy.
Checkpoint ZIP hashes can also vary with archive metadata; a different hash alone
does not establish different learned weights.

## Replay without retraining

From the repository root after `pip install -e '.[dev]'`:

```bash
python -m rl_whiteboard.evaluation.benchmark --split validation \
  --ppo-factory rl_whiteboard.training.train_ppo:ppo_factory \
  --ppo-checkpoint reproducibility/2026-12-08/reproduction.zip \
  --expected-model-sha256 bfa706275809384b0e57938c81c4ed8b5e266fe459ca078921463a66ba3c1e87 \
  --output results/replay-validation
```

To audit the already-exposed test split with this unchanged method, replace
`--split validation` with `--split test` and use another output directory.
The common evaluator defaults to inference seeds 175-179; the trainer's internal
smoke comparison uses config seeds 175-177. These are different episode counts.
No inference seeds constitute independent training seeds. Both CSV and full JSON
outputs are preserved in `validation/` and `test/`, with checkpoint provenance.
The original audit summaries remain separately identified in `model_audit.json`.

## Untrained architecture control

```bash
python -m rl_whiteboard.evaluation.controls \
  --output results/controls/validation.json
```

`untrained_control.json` records 108 validation cases, random placement-network
weights initialized with torch seed 175, and connection gain manually set to
+0.1, without optimization. It completes 108/108 graphs and scores 54.92% on
layout. The target-adjacency connection prior plus masking is sufficient for
perfect graph completion under deterministic inference; completion alone does
not establish learning of BST relationships. Placement quality must be evaluated
separately. The earlier exploratory control in `model_audit.json` used a different
random initialization; its layout is not the seeded control measurement.

Left and right chains have identical observations despite opposite layout-side
requirements. That limitation is not fixable by further training alone. Adding
node rank/left-right indicators would be a new method requiring retraining,
checkpoint versioning, and a genuinely fresh holdout; this patch preserves the
historical observation and policy for reproducibility.
