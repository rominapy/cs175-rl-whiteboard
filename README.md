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

Repository scaffold only. The environment, reward function, agents, training,
evaluation, and renderer still need implementation. No trained model or results
are included.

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
tests/                         Environment and metric tests to be added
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
