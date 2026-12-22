import numpy as np
import os
import json
import argparse
import heapq
import re
from problem import Problem

# für Astar-no-heuristic
class NullHeuristic:
    def __init__(self, problem_specification):
        pass

    def estimate(self, state):
        return 0

class Heuristic:
    def __init__(self, problem_specification):
        self.packages = problem_specification["packages"]
        self.depot_position = problem_specification["parameters"]["depot_position"]
        # kleinsten Wert für Schrittkosten als Multiplikator definieren
        val = []
        for c in problem_specification["terrain_costs"].values():
            if c > 0:
                val.append(c)
        self.min_cost = min(val)

    def estimate(self, state):
        current_location = [state[0], state[1]]
        collected_packages = state[2]
        cost = 0
        # aktuelle Position, nicht gesammelte Pakete, Depot in nodes_to_reach
        nodes_to_reach = []
        nodes_to_reach.append(current_location)
        for package in self.packages:
            v = package["position"]
            if collected_packages[package["id"]] == False:
                nodes_to_reach.append(v)
        nodes_to_reach.append(self.depot_position)
        # Prim-Algorithmus für MST
        visited = [False] * len(nodes_to_reach)
        visited[0] = True
        while not all(visited):
            cheapest = np.inf
            ind = None
            for i in range(len(nodes_to_reach)):
                if visited[i]:
                    for j in range(len(nodes_to_reach)):
                        if not visited[j]:
                            distance = (
                                abs(nodes_to_reach[i][0] - nodes_to_reach[j][0])
                                + abs(nodes_to_reach[i][1] - nodes_to_reach[j][1])
                            )
                            if distance < cheapest:
                                cheapest = distance
                                ind = j
            visited[ind] = True
            cost += cheapest
        return cost * self.min_cost

class Solver:
    def __init__(self):
        self.n_expansions = 0
        self.total_cost = 0
        self.mode = "Astar-with-heuristic"

    def get_priority(self, g, h):
        if self.mode == "greedy":
            return h
        else:
            return g + h
    
    def get_solution(self, node):
        actions = []
        while node[2] is not None:
            actions.append(node[3])
            node = node[2]
        actions.reverse()
        return actions

    def solve(self, problem, heuristic):
        # (state, g, parent, action)
        node = (problem.get_initial_state(), 0, None, None)
        state = node[0]
        g = node[1]
        # Zähler für Heap, damit bei gleicher Priorität nicht Aktionen miteinander verglichen werden
        count = 0
        priority = self.get_priority(g, heuristic.estimate(state))
        # Zähler für Expandierungen
        n_expansions = 0
        # Dictionary für günstigste bisher bekannte Pfadkosten pro Zustand
        best_g = {}
        best_g[state] = 0
        heap = []
        heapq.heappush(heap, (priority, count, node))
        count += 1
        while heap:
            # Tupel von Heap und Node entpacken
            heap_tupel = heapq.heappop(heap)
            node = heap_tupel[2]
            state = node[0]
            g = node[1]
            # if True --> Zustand wurde bereits günstiger erreicht
            if g > best_g[state]:
                continue
            # Zieltest
            if problem.is_goal_state(state):
                self.n_expansions = n_expansions
                self.total_cost = float(g)
                return self.get_solution(node)
            # Expansion
            n_expansions += 1
            for a in problem.get_actions(state):
                next_state, cost = problem.take_action(state, a)
                new_g = g + cost
                if self.mode == "greedy":
                    # Zustand wird nur bei erstem Entdecken eingefügt werden
                    if (next_state not in best_g):
                        best_g[next_state] = new_g
                        priority = self.get_priority(new_g, heuristic.estimate(next_state))
                        new_node = (next_state, new_g, node, a)
                        heapq.heappush(heap, (priority, count, new_node))
                        count += 1
                else:
                    if (next_state not in best_g) or (new_g < best_g[next_state]):
                        best_g[next_state] = new_g
                        priority = self.get_priority(new_g, heuristic.estimate(next_state))
                        new_node = (next_state, new_g, node, a)
                        heapq.heappush(heap, (priority, count, new_node))
                        count += 1
        raise ValueError("Problem not solvable")



if __name__ == "__main__":
    # parsing of commandline arguments
    parser = argparse.ArgumentParser("My amazing solvers.")
    parser.add_argument("solver")
    parser.add_argument("filename")
    args = parser.parse_args()

    # load problem specification
    if not os.path.exists(args.filename):
        raise ValueError("File not found.")
    
    with open(args.filename, "r") as f:
        problem_specification = json.load(f)
           
    problem = Problem(problem_specification=problem_specification)

    if args.solver == "Astar-with-heuristic":
        heuristic = Heuristic(problem_specification=problem_specification)
    elif args.solver == "Astar-no-heuristic":
        heuristic = NullHeuristic(problem_specification=problem_specification)
    elif args.solver == "greedy":
        heuristic = Heuristic(problem_specification=problem_specification)
    else:
        raise ValueError("Invalid solver")
    solver = Solver()
    solver.mode = args.solver
    action_sequence = solver.solve(problem, heuristic)
    result = {
        "action_sequence": action_sequence,
        "n_expansions": solver.n_expansions,
        "total_cost": solver.total_cost
    }
    with open("solution.json", "w") as f:
        json.dump(result, f)
