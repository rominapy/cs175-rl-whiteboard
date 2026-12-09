# Training results

The reward and the masked PPO trainer are wired to the environment. The saved run used seed 175 for 122,880 steps: alpha for 40,960 steps on the 36 three-node train cases, then beta for 81,920 steps on all 108 train cases in `fixtures/evaluation_v1.json`. Every generation family is in both phases. Validation and test cases are not. The mean shaped episode reward was 6.35 across 19,920 finished episodes. The learned edge gain was 4.80, starting from 0. The checkpoint is the local file `models/ppo_seed175.zip`. Its SHA256 is `2bbc660302ca6210c4ebd0f97066bac59758270d88f329e47adbb076a853bef4`. The packages that produced it were numpy 2.5.5, gymnasium 1.4.0, stable-baselines3 2.9.2, sb3-contrib 2.9.2, and torch 2.15.0. Those values are also stored in `configs/initial_experiment.json`.

PPO settings were learning rate 0.0003, rollout length 512, batch size 64, discount 0.99, entropy coefficient 0.01, and hidden widths 128 and 128, on CPU. Illegal actions are masked out of the distribution during the rollout and the PPO update. Placement logits come from the MLP. Connection logits are the edge gain times the target-adjacency bit with the same parent and child index, so a memorized chain action cannot cancel that bit. The environment still stores an edge only when the policy emits the connection action. The checkpoint and `results/` stay out of git. A new clone recreates the run with the first command below, or loads a copy of the zip with the same checksum.

```bash
python -m rl_whiteboard.training.train_ppo --full
python -m rl_whiteboard.training.train_ppo --eval-only --model models/ppo_seed175.zip
python -m rl_whiteboard.evaluation.benchmark --split validation \
  --ppo-factory rl_whiteboard.training.train_ppo:ppo_factory \
  --output results/comparison/ppo-validation
```

## Reward

One action term is paid on every step:

| Outcome | Weight |
| --- | ---: |
| Illegal action | -0.2 |
| Valid placement | +0.5 |
| Correct BST edge | +1.0 |
| Legal but incorrect edge | -0.5 |

On a terminal step the same reward also adds `1.0 * layout_quality_pct / 100`. Successful completion adds +5.0. An unsuccessful timeout adds -1.0. Completion and timeout are mutually exclusive, and both stay zero before the episode ends.

On the empty three-node case `[10, 5, 15]`, seed 175, the reloaded policy chose actions `19, 45, 65, 56, 66`. It drew edges `(10, 5)` and `(10, 15)`. Those are the target edges. Graph accuracy was 100%, layout quality was 66.7%, reward was 9.17, the episode terminated, and `successful_completion` was true. No action was illegal. Hierarchy on that drawing was 0: the children are not below the parent on the correct side. The graph is the target graph. The geometry is not the rule-based layout.

## Learning curve

The curve covers 19,920 finished episodes. The line is a trailing mean of up to 100 episode rewards.

![PPO learning curve](figures/learning_curve.png)

## Frozen validation, 3–5 nodes

The same checkpoint was loaded, not retrained, and scored on all 108 validation cases in `fixtures/evaluation_v1.json` (SHA256 `9ea294ebfe41aa12a2453652641a759eb9ced946a27ee8fc760cbd706f09090b`). Random and PPO used seeds 175–179. The rule-based planner was run once per case. Outputs are in `results/comparison/ppo-validation/`. The same checkpoint was then scored once on the test split, below, and was not changed afterward.

| Policy | Episodes | Completion | Graph accuracy | Layout quality | Invalid actions |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPO | 540 | 100% (540) | 100% | 63.5% | 0 |
| Random | 540 | 2.0% (11) | 73.4% | 57.1% | 0 |
| Rule-based | 108 | 100% | 100% | 98.4% | 0 |

The 95% case-cluster bootstrap interval for PPO layout quality is 61.0% to 65.7%. Completion and graph accuracy were 100% on every validation case, so those intervals are degenerate. The bars are variation across cases, not across trained models. This is one training seed.

PPO layout components on the 540 episodes were spacing 0.772, hierarchy 0.193, and crossing 0.940. Random was 0.793, 0.046, and 0.874. The rule-based planner was 0.951, 1.000, and 1.000. PPO is above random on layout because more edges point the right way and fewer of them cross. It is still far from the planner on hierarchy.

PPO by node count, including empty boards and boards with obstacles. Completion and graph accuracy are 100% in each row, and invalid actions are 0.

| Nodes | Episodes | Layout quality |
| --- | ---: | ---: |
| 3 | 180 | 72.2% |
| 4 | 180 | 58.1% |
| 5 | 180 | 60.2% |

By obstacle count, across 3–5 nodes, completion and graph accuracy are again 100% and invalid actions are 0:

| Obstacles | Episodes | Layout quality |
| --- | ---: | ---: |
| 0 | 180 | 63.9% |
| 4 | 180 | 63.1% |
| 8 | 180 | 63.5% |

By generation family, 135 episodes each. Completion and graph accuracy are 100% in each family, including balanced trees.

| Family | Layout quality |
| --- | ---: |
| Balanced | 63.5% |
| Left chain | 71.0% |
| Right chain | 57.6% |
| Shuffled | 61.9% |

![Validation overall](figures/validation_comparison.png)

![Validation by node count](figures/ppo_validation_node_count.png)

![Validation by obstacle count](figures/ppo_validation_obstacle_count.png)

![Validation by tree family](figures/ppo_validation_generation_family.png)

## Frozen test split

The checkpoint above was loaded and scored on all 108 test cases. Same seeds, 175–179. No retraining and no change to the method. Outputs are in `results/comparison/ppo-test/`.

| Policy | Episodes | Completion | Graph accuracy | Layout quality | Invalid actions |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPO | 540 | 100% (540) | 100% | 64.8% | 0 |
| Random | 540 | 2.4% (13) | 73.6% | 57.5% | 0 |
| Rule-based | 108 | 100% | 100% | 98.4% | 0 |

The PPO layout interval is 62.2% to 67.1%. Completion and graph accuracy were 100% on every test case, so those intervals are degenerate. PPO hierarchy was 0.201, spacing 0.807, and crossing 0.935. Random was 0.048, 0.793, and 0.885. The planner was 1.000, 0.951, and 1.000.

Completion and graph accuracy are 100% at 3, 4, and 5 nodes, at 0, 4, and 8 obstacles, and on balanced, left-chain, right-chain, and shuffled trees. Invalid actions are 0 in every group. Layout quality is 72.7% at 3 nodes, 59.3% at 4, and 62.4% at 5. By family it is 59.6% balanced, 71.8% left chain, 64.9% right chain, and 62.8% shuffled.

## December 8 verification and controls

The original checkpoint and raw PPO outputs were not available in the fetched
repository. A separate full reproduction has now been archived with its weights,
training manifest, and validation/test episode outputs in
[the reproduction package](../reproducibility/2026-12-08/README.md).
It reproduces 100% graph completion, but yields 68.51% validation and 67.80% test
layout quality rather than the original 63.49% and 64.77%. The earlier tables
remain the original reported measurements; they have not been silently replaced.

A seeded, untrained policy with manually positive target-edge gain also completes
108/108 validation cases, with 54.92% layout quality. This control shows that
perfect graph completion can arise from the explicit target-adjacency prior
without optimization. Do not interpret the completion target alone as evidence
of learned BST relationships. Learning claims require placement-quality evidence
and appropriate controls. The current observations cannot distinguish opposite
left/right chains, which limits what any policy can learn about horizontal order.

The environment now normalizes JSON obstacle lists to tuple cells internally.
Existing benchmarks already passed tuples, so this bug fix preserves their
semantics. Future training manifests record model/dataset checksums and torch
thread count; common-evaluator outputs record the selected model checksum and
policy class. The report source now uses versioned figures extracted from the
historical PDF, preserving the original illustrations rather than substituting
reproduction plots.
