from typing import Tuple, Dict, Any
from numpy.typing import NDArray
import numpy as np
import re

class Problem:
    def __init__(self, problem_specification:Dict[str, Any]):
        """
        Initializes the problem. Specification should be the content of the json-file with the problem description.
        """
        self.setup(problem_specification)

    def setup(self, problem_specification:Dict[str, Any]):
        """
        Parse problem configuration and store internally.
        """
        # store general problem information
        self.grid_width = problem_specification["parameters"]["grid_width"]
        self.grid_height = problem_specification["parameters"]["grid_height"]
        self.start_position = problem_specification["parameters"]["start_position"]
        self.depot_position = problem_specification["parameters"]["depot_position"]
        self.packages = problem_specification["packages"]
        self.num_packages = len(self.packages)
        self.grid_map = problem_specification["grid_map"]
        self.terrain_costs = problem_specification["terrain_costs"]

        assert len(self.grid_map) == self.grid_height
        for y in range(self.grid_height):
            assert len(self.grid_map[y]) == self.grid_width

        # parse costs for solving tasks with workers
        all_costs = [[] for _ in range(self.grid_height)]
        for y in range(self.grid_height):
            for x in range(self.grid_width):
                all_costs[y].append(self.terrain_costs[self.grid_map[y][x]])
        self.all_costs = np.array(all_costs)

        # map from package positions to id
        self.package_pos_to_id = {}
        for package in self.packages:
            k, v = package["id"], package["position"]
            self.package_pos_to_id[tuple(v)] = k

    def get_initial_state(self) -> Tuple[int, int, Tuple[bool, ...]]:
        return (self.start_position[0], self.start_position[1], tuple([False for _ in range(self.num_packages)]))
    
    def is_valid(self, state: Tuple[int, int, Tuple[bool, ...]]):
        """
        Checks whether state is valid. Throws an exception if it is not valid.
        """
        assert len(state) == 3
        assert len(state[2]) == self.num_packages
        assert (state[0] >= 0) and (state[0] < self.grid_width)
        assert (state[1] >= 0) and (state[1] < self.grid_height)
    
    def is_goal_state(self, state: Tuple[int, ...]) -> bool:
        """
        Test whether state is a goal of the problem.
        The state must be provide as a tuple as this function is to be used by the problem solver.
        """
        x, y, package_states = state
        self.is_valid(state)
        try:
            if np.all(package_states) and (x == self.depot_position[0]) and (y == self.depot_position[1]):
                return True
            else:
                return False
        except:
            raise ValueError("Invalid state in goal test: ", state)
        
    def get_actions(self, state: Tuple[int, int, Tuple[bool, ...]]):
        """
        Get list of possibel actions in a state.
        """
        x, y, _ = state
        self.is_valid(state)

        # list of unsolved tasks
        actions = []
        if (x > 0) and (self.all_costs[y,x-1] > 0):
            actions.append("Links")
        if (x < self.grid_width - 1) and (self.all_costs[y,x+1] > 0):
            actions.append("Rechts")
        if (y > 0) and (self.all_costs[y-1,x] > 0):
            actions.append("Aufwaerts")
        if (y < self.grid_height - 1) and (self.all_costs[y+1,x] > 0):
            actions.append("Abwaerts")
        return actions

    def take_action(self, state: Tuple[int, ...], action: Tuple[int, int]) -> Tuple[Tuple[int, ...], float]:
        """ 
        Return state and cost for taking the given action in the given state.
        """
        x, y, package_states = state
        self.is_valid(state)
        assert isinstance(action, str)
        assert action in ["Links", "Rechts", "Aufwaerts", "Abwaerts"]

        if action == "Links":
            x = x - 1
        elif action == "Rechts":
            x = x + 1
        elif action == "Aufwaerts":
            y = y - 1
        else:
            y = y + 1      

        cost = self.all_costs[y][x]

        pos = (x,y)
        if pos in self.package_pos_to_id:
            pid = self.package_pos_to_id[pos]
            package_states = list(package_states)
            package_states[pid] = True
            package_states = tuple(package_states)

        new_state = (x, y, package_states)
        return new_state, cost