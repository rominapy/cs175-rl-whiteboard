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
