# Interactive RL-Driven Whiteboard for Visual Learning

CS 175, Team 3: Ivan Yu, Adhvaith Ravi, and Romina Pouya.

Investigate whether a reinforcement learning agent can construct correct,
readable binary search tree (BST) diagrams while adapting to canvas constraints.

## Project scope

- Fixed 8 x 8 grid with simple obstacles.
- Initially 3-node BSTs; expand to 3-5 nodes with obstacles.
- Fixed node introduction order, alternating placement and connection stages.
- Agent chooses node positions and connection endpoints; environment renders
  straight edges and labels.
- PPO with Gymnasium, Stable-Baselines3, NumPy, and Matplotlib.
- Optional extensions: up to 7 nodes and linked lists.
- Out of scope: NLP, freehand drawing, and a full tutoring system.

Input: a BST insertion sequence (for example `[10, 5, 15, 3]`), canvas occupancy,
and the current diagram. Output: drawing actions, a completed diagram, and a
step-by-step visualization.

## Status

The standalone renderer, rule-based layout baseline, snapshot metrics, and ten
validated starter cases are implemented. The team has added environment reset,
step, action masks, and terminal evaluation. Its reward is currently zero;
reward shaping, PPO training, full evaluation runs, and episode
playback remain.
The random baseline now runs seeded episodes through the environment.
No trained model or evaluation results are included.

## Render example diagrams

After setup, run `python -m rl_whiteboard.visualization.renderer` to save empty,
three-node BST, and obstacle examples under `results/renderer/`.

```python
import matplotlib.pyplot as plt
from rl_whiteboard.visualization.renderer import render_diagram

fig = render_diagram(
    {10: (4, 1), 5: (2, 3), 15: (6, 3)},
    [(10, 5), (10, 15)],
    obstacles=[(1, 1), (2, 2)],
    output_path="results/my_bst.png",
)
plt.close(fig)
```

Coordinates are integer cell centers from 0 to 7, with row 0 at the top. Edges
reference node keys as `(parent, child)`. The renderer displays the supplied
snapshot without checking BST correctness or repairing invalid layouts, so it
can also visualize failed episodes. Ivan's environment can supply these same
inputs without coupling the renderer to Gymnasium.

## Score diagrams and load starter cases

```python
from rl_whiteboard.evaluation import evaluate_diagram, load_cases

scores = evaluate_diagram(
    [10, 5, 15],
    {10: (4, 1), 5: (2, 3), 15: (6, 3)},
    [(10, 5), (10, 15)],
    action_count=5,
    invalid_action_count=0,
)
print(scores)
cases = load_cases("fixtures/starter_cases.json")
test_cases = [case for case in cases if case["split"] == "test"]
```

Run `pytest -q` after setup. See [metric definitions and fixture limitations](docs/evaluation.md#implemented-snapshot-scoring).
The fixture witnesses verify possible layouts; they are not trained-agent results.

## Run the rule-based baseline

```bash
python -m rl_whiteboard.baselines.rule_based
```

This defaults to training fixtures and saves diagrams, scores, and action traces
under `results/rule_based/`. Use `--split validation` for validation or `--split all`
for a one-time smoke check of every starter case. Do not tune on test cases.

```python
from rl_whiteboard.baselines.rule_based import plan_layout

result = plan_layout([10, 5, 15], obstacles=[(3, 0), (4, 0)])
print(result.positions, result.edges, result.complete, result.failure_reason)
```

The planner uses inorder ranks and tree depth with greedy obstacle avoidance.
It derives correct BST connections directly from the insertion sequence. It is
an informed deterministic baseline, not an environment rollout or PPO policy.
It can fail on feasible boards; see [baseline limitations](docs/evaluation.md#rule-based-baseline).

## Run the random baseline

```bash
python -m rl_whiteboard.baselines.random_policy
```

Runs train cases with ten fixed seeds and saves scores, action traces, snapshots,
and example diagrams under `results/random/`. Choose other seeds with
`--seeds 175 176 177` or use `--split validation`. The policy samples the valid
action mask without reading target edges. The current environment supports up
to five nodes; seven-node cases are reported as skipped. See
[random evaluation details](docs/evaluation.md#random-baseline).

## Setup

Use Python 3.11 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
ruff check .
```

The dependency ranges in `pyproject.toml` are initial constraints, not a tested
lockfile. Resolve and record the working environment before running experiments.

## Structure

```text
configs/                       Initial experiment specification
src/rl_whiteboard/
  envs/                        Gymnasium environment and rewards
  baselines/                   Random and rule-based policies
  evaluation/                  Metrics and held-out evaluation
  visualization/               Diagram rendering and episode playback
docs/                          Design, evaluation plan, and milestones
tests/                         Metric and baseline checks; environment tests pending
notebooks/                     Exploratory analysis
data/                          Local generated cases (ignored)
models/                        Local checkpoints (ignored)
results/                       Local experiment outputs (ignored)
```

See [the three-person work plan](PLAN.md), [the design plan](docs/design.md), [evaluation plan](docs/evaluation.md),
and [milestones](docs/roadmap.md). Start with the Week 6 checklist.

## Team workflow

Create a branch per task and open a pull request into `main`. Include the change,
how it was verified, and any experiment configuration and random seeds. Keep
generated data, checkpoints, credentials, and student IDs out of commits.

No open-source license has been selected; the team should agree before adding one.
