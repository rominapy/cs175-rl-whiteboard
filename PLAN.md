# Three-person project plan

CS 175 Team 3: Ivan Yu, Adhvaith Ravi, and Romina Pouya.

These are proposed ownership assignments to help the team start in parallel;
they can be swapped based on interests. Each person owns implementation,
verification, and documentation for their area. Week numbers follow the proposal.

## Responsibilities

| Teammate | Primary ownership | Main deliverables | Reviewer |
| --- | --- | --- | --- |
| Ivan Yu | Environment and BST representation | Gymnasium environment, placement/connection stages, validity rules, obstacle support, environment tests | Adhvaith |
| Adhvaith Ravi | Reinforcement learning and experiments | Reward implementation with Ivan, PPO training, curriculum, reproducible runs, learning curves | Romina |
| Romina Pouya | Baselines, evaluation, and visualization | Random and rule-based policies, metrics, held-out cases, renderer and playback, comparison figures | Ivan |

All three contribute to integration, report writing, and the final presentation.
Keep the renderer simple initially so evaluation and baselines stay on schedule.

## First team session: agree on interfaces

- [ ] All: review `docs/design.md` and settle action encoding, duplicate keys,
  obstacle/edge rules, invalid actions, stage progression, and episode limits.
- [ ] Ivan: document the observation layout, fixed action space, `reset` options,
  and the meaning of `terminated` versus `truncated`.
- [ ] Adhvaith: confirm that the encoding works with Stable-Baselines3 PPO;
  agree on reward components and how invalid candidates are handled.
- [ ] Romina: define episode records and metric inputs; agree on which action
  candidates the random baseline may sample without revealing correct answers.
- [ ] All: select split seeds, feasibility rules, and a small shared sanity case:
  insertion sequence `[10, 5, 15]` on an empty 8 x 8 grid.

Suggested shared contract: expose node positions, selected edges, target edges,
obstacles, drawing stage, and action counts in an episode record. Report reward
components and completion information in `info`. These are design suggestions,
not APIs already implemented.

## Week 6: Environment and random baseline

| Owner | Tasks | Done when |
| --- | --- | --- |
| Ivan | Build BST target generation and the Gymnasium environment; implement root handling, placement, connection choices, invalid actions, and timeout | Seeded resets are reproducible; spaces match returned values; environment checker and behavior tests pass |
| Adhvaith | Set up PPO training entry point and configuration loading against the agreed interface; help verify reward signals | A short rollout/training smoke run finishes and saves its configuration and seed |
| Romina | Implement random baseline, simple static renderer, and episode-record collection | Random episodes produce inspectable diagrams and machine-readable action traces |

Integration gate: run the same 3-node case end to end using the environment and
random policy. Verify both a successful action sequence and incorrect actions.

## Week 7: Alpha PPO on three nodes

| Owner | Tasks | Done when |
| --- | --- | --- |
| Ivan | Stabilize stage transitions, termination, and reward geometry; add regression checks for discovered bugs | Correct and incorrect diagrams produce expected completion signals and reward terms |
| Adhvaith | Implement/tune reward weights with Ivan; train PPO on empty 3-node canvases; save checkpoints and learning curves | Saved model reloads and evaluates; runs record seeds, versions, settings, and training steps |
| Romina | Implement graph accuracy, completion, action-count metrics, and initial comparison plots | PPO and random use the same cases and metric code; diagrams can be visually checked |

Integration gate: demonstrate one saved PPO model and compare its results with
random on a fixed evaluation set. Report actual outcomes even if learning fails.

## Week 8: Beta with obstacles and both baselines

| Owner | Tasks | Done when |
| --- | --- | --- |
| Ivan | Extend to 3-5 nodes and simple obstacles; validate feasibility and geometry rules | Blocked cells, overlaps, duplicate edges, and supported tree sizes behave consistently |
| Adhvaith | Add curriculum from 3-node empty canvases to 3-5 nodes with obstacles; run controlled reward experiments | Comparable checkpoints and run logs are available without tuning on held-out test cases |
| Romina | Implement rule-based layout with basic obstacle handling; freeze held-out cases; add spacing, hierarchy, and crossing metrics | All three policies run through one evaluator with separate layout components and failure counts |

Integration gate: compare PPO, random, and rule-based policies on identical
held-out cases, including unseen obstacle configurations. Define layout scoring
before interpreting results; keep it consistent across policies.

## Week 9: Integration and report buffer

This is a suggested internal buffer between the proposal's beta and final dates.

- [ ] Ivan: fix environment defects and document constraints and feasibility.
- [ ] Adhvaith: finish planned multi-seed runs and investigate unstable learning.
- [ ] Romina: finish step-by-step playback, comparison figures, and results tables.
- [ ] All: review failures, write report sections, and rehearse a minimal demo.

Freeze the core feature set here. Try 7-node cases only if the 3-5 node pipeline
is stable. Linked lists are optional and should not delay the final evaluation.

## Week 10: Final deliverables

- [ ] Ivan: write environment/MDP and validity-rule sections; review final diagrams.
- [ ] Adhvaith: write PPO, reward, curriculum, and training-method sections.
- [ ] Romina: write baseline/evaluation sections and assemble figures and demo.
- [ ] All: interpret results, discuss limitations, review the complete report,
  verify reproduction instructions, and practice the presentation.

Final package: runnable code, experiment configurations and seeds, model artifact
locations, evaluation tables, reward curves, example action traces, step-by-step
demo, and final report. Large artifacts remain outside Git.

## Success criteria

The proposal targets at least 80% completion on feasible 3-5 node BST cases and
at least 20 percentage points above random. These are research goals, not
guaranteed outcomes. Compare layout quality with the rule-based baseline without
assuming PPO will outperform it. Include sample counts, variability across seeds,
invalid-action counts, failures, and feasibility exclusions.

## Collaboration and handoffs

- Use branches such as `env/placement`, `rl/ppo-training`, and `eval/baselines`.
- Keep pull requests small; include verification steps and assign the reviewer
  listed above. Changes to shared interfaces require all three to review the plan.
- Meet briefly twice each week: one interface/blocker check and one integrated
  demo. Share blockers promptly rather than waiting for the next meeting.
- Ivan provides a stable environment to Adhvaith and episode records to Romina.
  Romina provides a shared evaluator to Adhvaith; Adhvaith provides checkpoints
  and action traces for visualization and comparison.
- If learning stalls, prioritize diagnosing state, action, reward, and completion
  behavior on the 3-node sanity case before expanding scope.
