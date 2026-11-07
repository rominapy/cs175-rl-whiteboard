# Design plan

This is a proposal-derived plan, not an implemented API.

## MDP

Observation: canvas occupancy (free, occupied, blocked), target BST relationships,
placed-node positions, existing edges, and drawing stage. Use a fixed-size
encoding compatible with the maximum supported node count.

Actions: `PlaceNode(x, y)` and `ConnectNodes(source, target)`. Nodes arrive in a
fixed order; placement and connection stages alternate. The root needs no
incoming edge. The policy must choose connection endpoints rather than receiving
the correct parent automatically.

Reward positive terms: valid placement, correct parent-child edges, appropriate
hierarchy and spacing, and successful completion. Negative terms: overlaps,
blocked cells, incorrect or duplicate edges, poor alignment, edge crossings,
and excessive invalid actions. Weights remain to be determined experimentally.

## Decisions to settle before implementation

- Define one fixed action encoding compatible with PPO and each drawing stage.
- Distinguish illegal candidates from legal but structurally incorrect choices.
  Baselines must not get correct target edges for free.
- Specify handling of invalid actions, stage advancement, completion, and timeout.
- Specify duplicate-key behavior in BST insertion sequences.
- Decide whether edges through blocked cells or other nodes are forbidden.
- Define geometry for hierarchy, spacing, and segment intersections.
- Define feasible layouts before excluding cases from evaluation.
- Set reward weights, step limits, training budget, and reproducible split seeds.

## First acceptance checks

Validate Gymnasium reset/step contracts and observation/action space membership.
Check deterministic resets with a seed, root placement, correct and incorrect
connections, overlap and obstacle handling, duplicates, termination, and timeout.
Run the Stable-Baselines3 environment checker before PPO training.
