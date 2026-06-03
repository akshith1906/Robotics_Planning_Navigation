from .prm import PRM
import numpy as np
import heapq

class Planner:
    def __init__(self, config):
        self.config = config
        self.prm = PRM(config)

    def plan(self, env_config, start=None, goal=None, already_removed=None):
        if start is None: start = env_config["start"]
        if goal is None: goal = env_config["goal"]
        if already_removed is None: already_removed = set()

        nodes, edges, obs_models, wall_models = self.prm.construct(env_config, already_removed)

        start_id = len(nodes)
        goal_id = len(nodes) + 1
        nodes.append(start)
        nodes.append(goal)

        def dist(a, b):
            return np.linalg.norm(np.array(a) - np.array(b))

        graph = {i: [] for i in range(len(nodes))}

        for u, v, cost, hit_set in edges:
            graph[u].append((v, cost, hit_set))
            graph[v].append((u, cost, hit_set))

        # K-Nearest Neighbor logic to guarantee graph connection for Waypoints
        dist_to_start = [(dist(start, nodes[i]), i) for i in range(len(nodes) - 2)]
        dist_to_start.sort()
        connected_start = 0
        
        for d1, i in dist_to_start:
            # Connect to nearby nodes OR force at least 5 connections
            if d1 <= self.prm.r_connect * 1.5 or connected_start < 5:
                hit = self.prm.segment_hits(start, nodes[i])
                if hit is None: continue # Strict Hard Wall block
                
                violations = len(hit - already_removed)
                cost = d1 + self.prm.mcr_weight * violations
                graph[start_id].append((i, cost, hit))
                graph[i].append((start_id, cost, hit))
                connected_start += 1

        dist_to_goal = [(dist(goal, nodes[i]), i) for i in range(len(nodes) - 2)]
        dist_to_goal.sort()
        connected_goal = 0
        
        for d2, i in dist_to_goal:
            if d2 <= self.prm.r_connect * 1.5 or connected_goal < 5:
                hit = self.prm.segment_hits(goal, nodes[i])
                if hit is None: continue
                
                violations = len(hit - already_removed)
                cost = d2 + self.prm.mcr_weight * violations
                graph[goal_id].append((i, cost, hit))
                graph[i].append((goal_id, cost, hit))
                connected_goal += 1

        # DIJKSTRA
        pq = [(0, start_id)]
        parent = {}
        best_cost = {start_id: 0}
        edge_hits = {}

        while pq:
            cost, u = heapq.heappop(pq)
            if u == goal_id: break
            if cost > best_cost.get(u, float('inf')): continue

            for v, ecost, hit in graph[u]:
                new_cost = cost + ecost
                if new_cost < best_cost.get(v, float('inf')):
                    best_cost[v] = new_cost
                    parent[v] = u
                    edge_hits[(u, v)] = hit
                    heapq.heappush(pq, (new_cost, v))

        if goal_id not in parent:
            return [], {"nodes": nodes, "edges": [(u, v) for u, v, _, _ in edges]}, [], obs_models

        path = []
        cur = goal_id
        hit_indices = set()

        while cur != start_id:
            path.append(nodes[cur])
            prev = parent[cur]
            if (prev, cur) in edge_hits:
                hit_indices |= edge_hits[(prev, cur)]
            cur = prev

        path.append(nodes[start_id])
        path.reverse()

        graph_data = {"nodes": nodes, "edges": [(u, v) for u, v, _, _ in edges]}
        return path, graph_data, list(hit_indices), obs_models
