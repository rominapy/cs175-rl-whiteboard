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
