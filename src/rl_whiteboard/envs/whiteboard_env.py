from numbers import Integral

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_whiteboard.envs.rewards import (
    resolve_reward_weights,
    reward_components,
    total_reward,
)
from rl_whiteboard.evaluation.metrics import bst_edges, evaluate_diagram

GRID = 8 # grid length
MAX_NODES = 5 
N_CELLS = GRID * GRID
N_ACTIONS = N_CELLS + MAX_NODES * MAX_NODES
OBS_SIZE = N_CELLS + 4 * MAX_NODES + 2 * MAX_NODES * MAX_NODES + 2

class WhiteboardEnv(gym.Env):       
    def __init__(self, reward_weights=None):
        super().__init__()
        self.reward_weights = resolve_reward_weights(reward_weights)
        self.observation_space = spaces.Box(low=0, high=1.0, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

        self.nodes = {}
        self.edges = []
        self.correct_edges = []
        self.insertion_sequence = []
        self.obstacles = []
        self.stage = 0 # 0 is node placement stage, 1 is node connecting stage (edge creation)
        self.next_node = 0
        self.step_count = 0
        self.step_limit = 30
        self.invalid_action_count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        sequence = list(options.get("sequence", [10, 5, 15]))
        correct_sequence = bst_edges(sequence)
        if len(sequence) > MAX_NODES:
            raise ValueError(f"At most {MAX_NODES} nodes are supported")
        obstacles = []
        for point in options.get("obstacles", []):
            try:
                x, y = point
            except (TypeError, ValueError) as exc:
                raise ValueError("Obstacles must be integer coordinate pairs") from exc
            if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (x, y)):
                raise ValueError("Obstacles must be integer coordinate pairs")
            if not (0 <= x < GRID and 0 <= y < GRID):
                raise ValueError("Obstacle coordinates must be inside the grid")
            cell = (int(x), int(y))
            if cell not in obstacles:
                obstacles.append(cell)
        self.insertion_sequence = sequence
        self.obstacles = obstacles
        self.nodes = {}
        self.edges = []
        self.correct_edges = []
        for edge in correct_sequence:
            self.correct_edges.append((self.insertion_sequence.index(edge[0]), self.insertion_sequence.index(edge[1])))
        self.stage = 0
        self.next_node = 0
        self.step_limit = 30
        self.step_count = 0
        self.invalid_action_count = 0
        return (self._get_obs(), {})

    def step(self, action):
        self.step_count += 1
        outcome = "invalid"

        if (0 <= action < N_CELLS and self.stage == 0):
            row = action // GRID
            col = action % GRID
        
            if ((col, row) in self.obstacles or (col, row) in self.nodes.values()):
                self.invalid_action_count += 1
            else:
                self.nodes[self.next_node] = (col, row)
                outcome = "placement"
                if (self.next_node == 0):
                    self.next_node += 1
                else:
                    self.stage = 1
        elif (N_CELLS <= action < N_ACTIONS and self.stage == 1):
            source = (action-N_CELLS) // MAX_NODES
            target = (action-N_CELLS) % MAX_NODES

            if (source in self.nodes and target in self.nodes and source != target and (source, target) not in self.edges):
                self.edges.append((source, target))
                outcome = (
                    "correct_edge"
                    if (source, target) in self.correct_edges
                    else "incorrect_edge"
                )
                self.stage = 0
                self.next_node += 1
            else:
                self.invalid_action_count += 1
        else:
            self.invalid_action_count += 1

        terminated = self.next_node == len(self.insertion_sequence)
        truncated = self.step_count >= self.step_limit
        evaluation = self._evaluate() if (terminated or truncated) else None
        components = reward_components(
            outcome, evaluation, truncated, self.reward_weights
        )
        info = {
            "step_count": self.step_count,
            "invalid_action_count": self.invalid_action_count,
            "reward_components": components,
        }
        if evaluation is not None:
            info["evaluation"] = evaluation
        return (self._get_obs(), total_reward(components), terminated, truncated, info)

    def _get_obs(self):
        occupancy = np.zeros(N_CELLS, dtype=np.float32)
        for obstacle in self.obstacles:
            occupancy[obstacle[0] + GRID*obstacle[1]] = 0.5
        for node in self.nodes.values():
            occupancy[node[0] + GRID*node[1]] = 1

        nodes = np.zeros(3*MAX_NODES, dtype=np.float32)
        for node in self.nodes:
            nodes[3*node] = 1
            nodes[3*node+1] = self.nodes[node][0] / GRID
            nodes[3*node+2] = self.nodes[node][1] / GRID

        correct_edges = np.zeros(MAX_NODES*MAX_NODES, dtype=np.float32)
        for edge in self.correct_edges:
            correct_edges[edge[0]*MAX_NODES + edge[1]] = 1

        edges = np.zeros(MAX_NODES*MAX_NODES, dtype=np.float32)
        for edge in self.edges:
            edges[edge[0]*MAX_NODES + edge[1]] = 1

        stage = np.zeros(2, dtype=np.float32)
        stage[self.stage] = 1

        next_node = np.zeros(MAX_NODES, dtype=np.float32)
        if (self.next_node < MAX_NODES):
            next_node[self.next_node] = 1

        return np.concatenate([occupancy, nodes, correct_edges, edges, stage, next_node])

    def action_masks(self):
        mask = np.zeros(N_ACTIONS, dtype=bool)
        if (self.next_node >= len(self.insertion_sequence)):
            return mask
        if (self.stage == 0):
            for a in range(N_CELLS):
                row = a // GRID
                col = a % GRID
                if ((col, row) not in self.obstacles and (col, row) not in self.nodes.values()):
                    mask[a] = True
        if (self.stage == 1):
            for source in range(MAX_NODES):
                for target in range(MAX_NODES):
                    if (source in self.nodes and target in self.nodes and source != target and (source, target) not in self.edges):
                        mask[N_CELLS + source*MAX_NODES + target] = True

        return mask

    def _evaluate(self):
        positions = {self.insertion_sequence[n]: self.nodes[n] for n in self.nodes}
        edges = []
        for edge in self.edges:
            edges.append((self.insertion_sequence[edge[0]], self.insertion_sequence[edge[1]]))

        return evaluate_diagram(self.insertion_sequence, positions, edges, self.obstacles, grid_size=GRID, action_count=self.step_count, invalid_action_count=self.invalid_action_count)



        


    
