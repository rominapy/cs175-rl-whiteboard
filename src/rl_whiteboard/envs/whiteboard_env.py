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
        self.stage = 0 # 0 is node placement stage, 1 is node connecting stage (edge creation)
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

    def step(self, action):
        self.step_count += 1

        if (0 <= action < N_CELLS and self.stage == 0):
            row = action // GRID
            col = action % GRID
        
            if ((col, row) in self.obstacles or (col, row) in self.nodes.values()):
                self.invalid_action_count += 1
            else:
                self.nodes[self.next_node] = (col, row)
                if (self.next_node == 0):
                    self.next_node += 1
                else:
                    self.stage = 1
        elif (N_CELLS <= action < N_ACTIONS and self.stage == 1):
            source = (action-N_CELLS) // MAX_NODES
            target = (action-N_CELLS) % MAX_NODES

            if (source in self.nodes and target in self.nodes and source != target and (source, target) not in self.edges):
                self.edges.append((source, target))
                self.stage = 0
                self.next_node += 1
            else:
                self.invalid_action_count += 1
        else:
            self.invalid_action_count += 1

        
            
        terminated = self.next_node == len(self.insertion_sequence)
        truncated = self.step_count >= self.step_limit
        info = {}
        info["step_count"] = self.step_count
        info["invalid_action_count"] = self.invalid_action_count
        return(np.zeros(OBS_SIZE, dtype=np.float32), 0.0, terminated, truncated, info)

    
