# Evaluation plan

Compare PPO with a random baseline and a rule-based tree-layout baseline with
basic obstacle handling. Use identical held-out cases for all policies.

## Metrics

1. Graph accuracy: percentage of required nodes and edges correctly represented.
   Record extra incorrect edges separately so they cannot hide behind recall.
2. Successful completion: all required nodes and edges present, no incorrect
   edges, and no invalid placements.
3. Layout quality: node spacing, hierarchy/alignment, and edge crossings.
   Publish the exact component definitions and aggregation weights.
4. Episode efficiency: total actions, including invalid attempts. Report failed
   episodes separately to avoid making early failures appear efficient.
5. Adaptability: performance on unseen obstacle configurations.

Targets from the proposal: at least 80% completion on feasible 3-5 node BSTs and
at least 20 percentage points above random. These are goals, not measured results.
Compare layout quality to the rule-based baseline without assuming PPO wins.

## Cases and reporting

- Sanity: correct 3-node BST on an empty canvas.
- Challenge: 5-node BST with predefined obstacles.
- Stretch: readable 7-node BST with multiple obstacles.

Reserve separate obstacle configurations for testing. Also record insertion
sequences and tree shapes to make overlap between splits explicit. Freeze test
cases before tuning; define and report feasibility filtering and excluded counts.
Record seeds, configuration, package versions, training steps, and checkpoints.
Report sample counts and variability across seeds alongside aggregate metrics.

Save action traces, side-by-side diagrams, and training reward curves for
qualitative review. Keep large generated artifacts outside Git.

## Implemented snapshot scoring

`evaluate_diagram(sequence, positions, edges, obstacles, grid_size=8,
action_count=None, invalid_action_count=None)` works independently of Gymnasium.
Positions map unique integer BST keys to integer `(column, row)` cell centers;
edges are directed `(parent, child)` pairs. Row 0 is at the top. Duplicate BST
keys are rejected. The evaluator builds target edges from the insertion sequence.

- Graph accuracy (%) = 100 times (present required nodes + correct required
  edges with both endpoints present) / (required nodes + required edges).
  Geometry is scored separately; accuracy is recall, so extra edges do not reduce
  it. Extras, duplicates, dangling edges, and missing items are reported separately.
- Completion requires exactly the target nodes and edges, no duplicate edges,
  and all nodes in bounds, outside blocked cells, and in distinct cells. Every
  node participating in an overlap counts as an invalid placement.
- Spacing score = minimum pairwise Euclidean distance / 2, capped at 1.
  Fewer than two nodes gives 0. The distance is also reported without normalization.
- Hierarchy score = fraction of required edges that exist with both endpoints,
  whose child is below its parent and on the proper left/right side for BST keys.
  Missing edges contribute zero. This does not measure exact level alignment.
- Crossings count intersections of unique drawable edges without shared node
  identities. Collinear overlap and touching count; edges sharing a node are
  excluded. Crossing score = 1 - crossings / eligible edge pairs (1 if none).
- Layout quality (%) is the equally weighted mean of spacing, hierarchy, and
  crossing scores, multiplied by 100. These initial weights are a team decision
  to review before final evaluation. Always report components with completion;
  even an empty diagram receives a crossing score of 1, so layout alone is not
  an overall correctness score.
- Action counts are supplied by the caller, including failed attempts. Unknown
  counts remain `None`; they cannot be inferred from the final diagram.

The current geometry uses cell centers and straight segments. Completion does
not reject edges passing through obstacles or nodes, or demand a particular
layout score. These rules must be settled with the environment owner before
claiming full environment validity. Malformed coordinates raise errors;
integer out-of-bounds node placements are scored as invalid rather than crashing.

## Starter fixtures

`fixtures/starter_cases.json` contains 10 curated cases: 4 train, 2 validation,
3 test, and 1 optional seven-node stretch case. Each has a stable ID, split,
insertion sequence, obstacles, and a `witness` with a valid example layout.
`load_cases(path)` checks IDs, split labels, obstacle separation, and witnesses.
Witnesses establish node-placement feasibility under the scoring rules above;
they are not agent results or reference solutions to feed into a learned policy.

Nonempty obstacle configurations differ across splits. The empty-board sanity
case is deliberately repeated between train and test, and some sequences/shapes
repeat; this is a smoke-test suite, not evidence of generalization. Do not tune
on test cases. A larger seeded dataset, agreed feasibility rules, and a frozen
benchmark are still needed for the final report. Store generated datasets in
`data/`; the small committed fixtures live outside that ignored directory.

## Rule-based baseline

`baselines.rule_based.plan_layout` derives the BST from the insertion sequence,
assigns ideal columns by sorted-key rank across the grid, and ideal rows by tree
depth (up to two rows per level). Nodes are processed in insertion order. For each
node, it chooses the nearest unblocked candidate by squared distance, breaking
ties by row then column. Candidates preserve strict global inorder columns,
reserve columns for intervening keys, place children below parents, and leave
enough rows for descendants. Strict columns also prevent overlapping nodes.

This is greedy placement with no backtracking. More nodes than grid columns are
unsupported, even when a layout with shared columns could fit. Obstacles can
also cause a partial failure on feasible boards. `complete=False` and
`failure_reason` distinguish planner failure; they do not establish infeasibility.
There is no guarantee of optimal spacing or no edge crossings. Edges are straight;
edge-obstacle and edge-node collisions are not checked under the current rules.

The result contains positions, edges, completeness, failure reason, and abstract
actions: root placement, then placement and parent connection for each next node.
These are planned drawing actions, not actions executed in Gymnasium. The report
counts emitted actions and zero invalid emitted actions; it does not count
internal candidate scans or measure environment retry behavior. An adapter will
be needed for reusable environment rollout reporting.

The team's initial `WhiteboardEnv` is now available (up to five nodes). An
integration test translates planned coordinates to cell IDs and BST keys to
node-index connection IDs, then replays every supported starter case. These
rollouts complete with zero invalid actions. A reusable rollout adapter and
environment-based report command remain to be added; the CLI above still reports
standalone snapshots, including the seven-node stretch case unsupported by the
current environment.

This baseline intentionally computes correct parent connections using BST rules;
the random policy must independently choose connection candidates. Compare the
policies as complete algorithms, and report layout separately from graph accuracy.
The CLI validates fixture witnesses as a data-integrity check, but the planner
accepts only sequences, obstacles, and grid size and cannot read those witnesses.

The CLI defaults to train cases and writes JSON action traces, per-case scores,
failure reasons, and PNG diagrams. Starter-case smoke performance is not a final
benchmark and does not measure learning or generalization. Test fixtures have
been inspected during implementation; use a newly frozen benchmark for final
performance claims.

## Random baseline

Run `python -m rl_whiteboard.baselines.random_policy` from the repository root.
By default this uses train fixtures with seeds 175 through 184. Override seeds
with `--seeds 1 2 3`, split with `--split validation`, and destination with
`--output results/my_random_run`. `--split all` is a development smoke check,
not a final benchmark. Unsupported grids and node counts are explicitly listed
as skipped, not counted as failures. The current runner supports 2-5 nodes on
the environment's fixed 8 x 8 grid; seven-node stretch cases are skipped.

At each step, `choose_action(mask, rng)` samples uniformly among true entries in
the environment's action mask using a local seeded NumPy generator. It receives
no observation, target edges, or reward. Connection candidates therefore include
legal but incorrect directed edges; the policy does not use the correct BST
parent to improve its chances. The environment still uses target edges for its
observations and final scoring, independently of this policy's decisions.

Each episode resets the environment and random generator with its recorded seed.
The same seeds are reused across cases for reproducible runs. A JSON report
contains numeric environment actions, an initial snapshot and one snapshot per
action, final scores, reward sum, termination/truncation flags, stop reasons,
sequence and obstacle inputs, seeds, and NumPy/Gymnasium versions. Snapshot node
labels are BST values; positions are stored as key/value pairs to retain integer
keys through JSON. A diagram is saved for the first seed of every supported case.
Generated outputs stay in ignored `results/`.

Summary statistics include completion rate, mean graph accuracy, mean layout
quality, invalid actions, and separate mean action counts for successful and
unsuccessful episodes, both overall and by split. Finishing all construction
stages does not imply a correct graph: use `successful_completion`, not just
`terminated`. No-valid-action dead ends are explicit failures rather than
attempts to sample an empty mask. An independent runner step bound guards
against future environment changes that fail to terminate.

The environment pays the shaped reward in `rl_whiteboard.envs.rewards`:
illegal action -0.2, valid placement +0.5, correct edge +1.0, incorrect legal
edge -0.5, plus `layout_quality_pct / 100` on a terminal step, +5.0 for
successful completion, and -1.0 for an unsuccessful timeout. Random action
selection still ignores that reward and samples the action mask. PPO, random,
and rule-based episodes in the shared benchmark use the same cases, validity
rules, and scoring. The rule-based policy remains a planner that derives BST
edges itself. Its scope is different from an environment rollout.

## Shared evaluation pipeline and frozen dataset

The new `fixtures/evaluation_v1.json` has 324 cases (108 per split), generated
with seed 1752026. Each split has three cases per combination of node count
(3, 4, 5), obstacle count (0, 4, 8), and generation family (balanced, left chain,
right chain, shuffled insertion). The actual tree shape is recorded because
shuffled insertion may reproduce another family's shape. Integer labels vary,
but labels alone do not create new observations in the current environment:
node slots and target adjacency, rather than key magnitudes, encode the target.
Tree shapes and empty boards can recur across splits; nonempty obstacle patterns
and full insertion sequences do not. This is a conditional benchmark of these
specified strata, not an exhaustive or uniformly sampled space of BST layouts.

Feasibility is certified by a randomly generated inorder/depth witness, with
obstacles sampled outside its occupied node cells. No baseline filters the cases.
This conditions the distribution on a particular witness construction and does
not guarantee difficult cases. Straight edges may intersect obstacles under the
current node-only validity definition. Witnesses are used for integrity checks;
policies do not receive them. Dataset creation refuses to overwrite the frozen
file. To change sampling rules, create a new version and record its provenance.

The shared runner replays both random and rule-based actions through the same
`WhiteboardEnv`, including the same mask, 30-action limit, terminal behavior,
and metrics. Greedy planner failures, early stops and timeouts remain failures.
Illegal actions from a supplied policy are counted rather than repaired. The
random policy never uses correct target edges. The rule-based policy derives
those edges using its predefined BST algorithm. Planned candidate scans are not
counted as environment actions. With valid actions and no retries, the current
stage design takes exactly 2n-1 actions, so efficiency is limited as a comparison
axis and should not be overstated.

Run these steps from the repository root after setup:

```bash
# Already committed; do not overwrite it or regenerate after seeing test scores.
# python -m rl_whiteboard.evaluation.dataset --output fixtures/evaluation_v1.json
python -m rl_whiteboard.evaluation.benchmark --split validation --output results/comparison/validation
python -m rl_whiteboard.evaluation.plots
python -m rl_whiteboard.visualization.matched_examples
```

The runner saves `comparison.json`, `episodes.csv` and `summary.csv`, with the
full dataset SHA256, commit, dirty-tree flag, software versions, selected split,
seeds, per-episode scores and actions. First-seed snapshots are retained per case
and policy. Random uses seeds 175-179, while the deterministic baseline is run
once per case rather than duplicating identical trials. Summary tables and plots
show overall and grouped performance, failure counts, and successful/unsuccessful
action counts separately. Error bars are descriptive 95% case-cluster bootstrap
intervals from 1,000 resamples; they are not uncertainty across PPO training seeds
or a guarantee of future performance. A 100% observed rate produces a degenerate
bootstrap interval and should not be read as certainty of universal success.

Matched examples default to predeclared validation IDs spanning 3/4/5 nodes and
0/4/8 obstacles, using the first recorded seed rather than choosing outcomes.
Each includes both policies' PNG, GIF, HTML viewer, scores, and a selection
manifest. Use explicit `--case-ids` to inspect other cases, including failures,
and disclose outcome-driven choices in any final report.

The test split was originally reserved during December 4 development and was
subsequently scored in the December 6 study. It has also been used to audit the
unchanged method. It is no longer an unseen holdout for future method changes.
Do not tune on its results; a new observation/policy requires a fresh holdout.
Any later test-driven algorithm change requires disclosure and, ideally, a fresh
holdout. The baseline validation results are development findings, not final
PPO evidence.

### Saved PPO checkpoint

Train, or reload the saved agent, from the repository root:

```bash
python -m rl_whiteboard.training.train_ppo --full
python -m rl_whiteboard.training.train_ppo --eval-only --model models/ppo_seed175.zip
python -m rl_whiteboard.evaluation.benchmark --split validation \
  --ppo-factory rl_whiteboard.training.train_ppo:ppo_factory \
  --output results/comparison/ppo-validation
python -m rl_whiteboard.evaluation.plots \
  --report results/comparison/ppo-validation/comparison.json \
  --output results/comparison/ppo-validation/plots
```

`--full` runs the configured curriculum on the train split of
`fixtures/evaluation_v1.json`: 40,960 steps on every 3-node training case,
then 81,920 steps on every 3–5 node training case. Validation and test cases
are not in those phases. The training seed is 175. `--eval-only` does not
train. It loads the checkpoint and runs `[10, 5, 15]` on an empty board, then
prints the action IDs, the edges the policy selected, the target edges, and
the shared diagram scores.

`ppo_factory(seed)` loads `models/ppo_seed175.zip` and returns a deterministic
selector. The runner calls that selector with copies of the observation and
mask. Fixture witnesses are not passed. The selector gives that mask to
`predict`, the same way training does. An empty mask stops the episode. An
illegal choice, if one is still emitted, is stepped and counted. It is not
replaced with a legal or correct edge. Evaluation seeds are not extra training
seeds. The saved run's package versions and the checkpoint SHA256 are in
[training_results.md](training_results.md).

Without `--ppo-factory`, PPO is marked pending and omitted from plots and
numeric tables. The December 4 package was produced that way. The validation
command above is the run that includes this checkpoint.
