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

The environment, shaped reward, masked PPO trainer, random baseline, rule-based
baseline, renderer, and playback viewer are implemented. The saved checkpoint
is the local file `models/ppo_seed175.zip`. It is not committed. Training used
seed 175 for 122,880 steps. The reward equation, package versions, learning
curve, and validation numbers are in [docs/training_results.md](docs/training_results.md).

## Reward

Each step pays one action term. Weights are in
[configs/initial_experiment.json](configs/initial_experiment.json):

- illegal action: -0.2
- valid placement: +0.5
- correct BST edge: +1.0
- legal but incorrect edge: -0.5

When the episode ends, the step also adds `layout_quality_pct / 100`. A
successfully completed diagram adds +5.0. An unsuccessful timeout adds -1.0.
Success and timeout are not both paid.

## Train PPO and run the saved agent

```bash
python -m rl_whiteboard.training.train_ppo --full
python -m rl_whiteboard.training.train_ppo --eval-only --model models/ppo_seed175.zip
python -m rl_whiteboard.evaluation.benchmark --split validation \
  --ppo-factory rl_whiteboard.training.train_ppo:ppo_factory \
  --output results/comparison/ppo-validation
```

`--full` retrains both curriculum phases and overwrites the checkpoint.
`--eval-only` loads the saved agent on `[10, 5, 15]` with no obstacles and
prints the edges that policy selected. The benchmark command scores the same
checkpoint on the frozen validation split, together with the random and
rule-based policies. Training and evaluation pass the action mask into PPO, so
illegal actions are removed from the distribution. If one is still emitted, it
is counted and not repaired. Connection logits are a learned gain times the
target-adjacency bit with the same index. The environment records an edge only
after the policy emits that connection action.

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

## Play back an episode

After generating a random report, run:

```bash
python -m rl_whiteboard.visualization.playback --case train-balanced-3 --seed 175
```

Open `results/playback/episode.html` in your browser for Play/Pause, Previous/Next,
a step slider, and speed control. `episode.gif` is a looping export for sharing.
Both files are self-contained and work offline. Step 0 shows the initial board;
each later step shows the recorded state after one action, including unchanged
states from invalid actions. This displays saved snapshots without rerunning PPO
or the environment.

Rule-based reports can be replayed too:

```bash
python -m rl_whiteboard.baselines.rule_based
python -m rl_whiteboard.visualization.playback --report results/rule_based/report.json --output results/playback/rule-based
```

For rule-based reports the viewer reconstructs snapshots from abstract drawing
commands; this is not a recorded environment rollout. Regenerate older rule-based
reports first so they include obstacle metadata. Use `--duration 1000` to set
milliseconds per frame or `--output results/playback/my-episode` to change the
output stem. Report files must contain the requested case and seed. Generated
playback files stay in ignored `results/` alongside the evaluation outputs.

## Shared baseline evaluation

The frozen `fixtures/evaluation_v1.json` contains 324 feasible cases, split evenly
into train, validation, and test sets. Validation and test were evaluated in the
December 6 report and the December 8 independent reproduction; the test split is
now exposed and must not be used to tune a new method.

The [reproduction archive](reproducibility/2026-12-08/README.md) contains a saved
checkpoint, full comparison outputs, and replay commands with SHA256 verification.
It is a new run: its layout scores differ from the original report. The original
checkpoint remains unavailable. An untrained architecture control also achieves
perfect graph completion, so that metric alone does not establish learned BST
relationships. See the archive for the control and the observation limitation.

```bash
python -m rl_whiteboard.evaluation.benchmark --split validation --output results/comparison/validation
python -m rl_whiteboard.evaluation.plots
python -m rl_whiteboard.visualization.matched_examples
```

These commands save scores, CSV tables, grouped plots, and matched playback for
the random and rule-based policies. Omit `--ppo-factory` and PPO stays marked
pending, which is how the December 4 package was produced. To include the saved
checkpoint, use the command in
[Train PPO and run the saved agent](#train-ppo-and-run-the-saved-agent).
See [the dataset, protocol, and adapter instructions](docs/evaluation.md#shared-evaluation-pipeline-and-frozen-dataset).
The [December 4 evaluation package](reports/evaluation-2026-12-04/START_HERE.txt) includes the editable writeup, validation results, plots, and playback examples.

## Setup

Use Python 3.11 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
ruff check .
```

The dependency ranges in `pyproject.toml` are initial constraints, not a tested
lockfile. The versions that produced `models/ppo_seed175.zip` are recorded in
`configs/initial_experiment.json`.

## Structure

```text
configs/                       Initial experiment specification
src/rl_whiteboard/
  envs/                        Gymnasium environment and rewards
  baselines/                   Random and rule-based policies
  evaluation/                  Metrics and held-out evaluation
  visualization/               Diagram rendering and episode playback
docs/                          Design, evaluation plan, and milestones
tests/                         Metric, environment, reward, and training checks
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
