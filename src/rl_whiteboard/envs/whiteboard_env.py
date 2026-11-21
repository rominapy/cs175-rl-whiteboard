import gymnasium as gym
from gymnasium import spaces
import numpy as np
from rl_whiteboard.evaluation.metrics import bst_edges

GRID = 8 # grid length
MAX_NODES = 5 
N_CELLS = GRID * GRID
N_ACTIONS = N_CELLS + MAX_NODES * MAX_NODES
OBS_SIZE = N_CELLS + 4 * MAX_NODES + 2 * MAX_NODES * MAX_NODES + 2

class WhiteboardEnv(gym.Env):       
    def __init__(self):
        super().__init__() 
        self.observation_space = spaces.Box(low=0, high=1.0, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

        self.nodes = {}
        self.edges = []
        self.correct_edges = []
        self.insertion_sequence = []
        self.obstacles = []
        self.stage = 0
        self.next_node = 0
        self.step_count = 0
        self.step_limit = 30
        self.invalid_action_count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options is None:
            self.insertion_sequence = [10, 5, 15]
            self.obstacles = []
        else:
            self.insertion_sequence = options.get("sequence", [10, 5, 15]) # defaults to 10 5 15
            self.obstacles = options.get("obstacles", [])
        self.nodes = {}
        self.edges = []
        correct_sequence = bst_edges(self.insertion_sequence)
        self.correct_edges = []
        for edge in correct_sequence:
            self.correct_edges.append((self.insertion_sequence.index(edge[0]), self.insertion_sequence.index(edge[1])))
        self.stage = 0
        self.next_node = 0
        self.step_limit = 30
        self.step_count = 0
        self.invalid_action_count = 0
        return (np.zeros(OBS_SIZE, dtype=np.float32), {})
