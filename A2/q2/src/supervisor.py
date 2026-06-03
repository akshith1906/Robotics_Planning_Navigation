import sys
import numpy as np
from pathlib import Path
from collections import deque

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from q1.src.planner import Planner
from .local_planner import LocalPlanner


class Supervisor:
    def __init__(self, config, initial_env_knowledge):
        self.config        = config
        self.env_knowledge = initial_env_knowledge

        self.global_planner = Planner(config)
        self.local_planner  = LocalPlanner(config)

        self.current_global_path = []
        self.path_index          = 0

        self.path_resolution = config.get('path_resolution', 0.1)

        self.history_window  = deque(maxlen=20)
        self.stall_threshold = config['simulation'].get('stall_threshold', 0.05)

        self.already_removed = set()

        walls = initial_env_knowledge.get('walls', [])
        self.env_knowledge.setdefault('walls', walls)

        self._trigger_replan(
            np.array(initial_env_knowledge['start']),
            np.array(initial_env_knowledge['goal'])
        )

    def _densify_path(self, sparse_path):
        if len(sparse_path) < 2:
            return np.array(sparse_path)

        dense = [sparse_path[0]]
        for i in range(1, len(sparse_path)):
            p0 = np.array(sparse_path[i - 1])
            p1 = np.array(sparse_path[i])
            seg_len = np.linalg.norm(p1 - p0)
            if seg_len < 1e-6:
                continue
            n_pts = max(int(np.ceil(seg_len / self.path_resolution)), 1)
            interp = np.linspace(p0, p1, n_pts + 1)[1:]
            dense.extend(interp.tolist())

        return np.array(dense)

    # ------------------------------------------------------------------
    # Global planning
    # ------------------------------------------------------------------

    def _trigger_replan(self, state_pos, goal):
        try:
            path, graph_data, hit_indices, obs_models = self.global_planner.plan(
                env_config      = self.env_knowledge,
                start           = state_pos,
                goal            = goal,
                already_removed = self.already_removed
            )
        except Exception as e:
            print(f"WARNING: plan() raised an exception: {e}")
            return False

        if len(path) > 0:
            self.current_global_path = self._densify_path(path)
            self.path_index          = 0
            self.already_removed.update(hit_indices)
            return True
        else:
            print("WARNING: Global Planner failed to find a valid trajectory.")
            return False


    def _update_map_knowledge(self, sensed_obstacles):
        new_obstacles_detected = False

        for circ in sensed_obstacles.get('circles', []):
            known = self.env_knowledge['obstacles'].get('circles', [])
            if not any(
                np.isclose(circ['x'], e['x']) and
                np.isclose(circ['y'], e['y']) and
                np.isclose(circ['r'], e['r'])
                for e in known
            ):
                self.env_knowledge['obstacles'].setdefault('circles', []).append(circ)
                new_obstacles_detected = True

        for rect in sensed_obstacles.get('rectangles', []):
            known = self.env_knowledge['obstacles'].get('rectangles', [])
            if isinstance(rect, dict):
                already_known = any(
                    isinstance(e, dict) and
                    np.isclose(rect['cx'],           e.get('cx',    0)) and
                    np.isclose(rect['cy'],           e.get('cy',    0)) and
                    np.isclose(rect['w'],            e.get('w',     0)) and
                    np.isclose(rect['h'],            e.get('h',     0)) and
                    np.isclose(rect.get('angle', 0), e.get('angle', 0))
                    for e in known
                )
            else:
                already_known = any(
                    not isinstance(e, dict) and np.allclose(rect, e)
                    for e in known
                )

            if not already_known:
                self.env_knowledge['obstacles'].setdefault('rectangles', []).append(rect)
                new_obstacles_detected = True

        return new_obstacles_detected


    def _check_stall_condition(self, state):
        self.history_window.append(state[:2])

        if len(self.history_window) == self.history_window.maxlen:
            window_arr = np.array(self.history_window)
            step_dists = np.linalg.norm(np.diff(window_arr, axis=0), axis=1)
            arc_length = float(np.sum(step_dists))
            if arc_length < self.stall_threshold:
                return True

        return False


    def _new_obstacle_threatens_path(self, sensed_obstacles):
        if len(self.current_global_path) == 0:
            return True

        path_xy     = self.current_global_path[:, :2]
        threat_dist = self.local_planner.R_robot + self.local_planner.safety_margin

        for circ in sensed_obstacles.get('circles', []):
            cx, cy, cr = circ['x'], circ['y'], circ['r']
            if np.min(np.linalg.norm(path_xy - np.array([cx, cy]), axis=1)) < cr + threat_dist:
                return True

        for rect in sensed_obstacles.get('rectangles', []):
            if isinstance(rect, dict):
                cx       = rect['cx']
                cy       = rect['cy']
                r_approx = 0.5 * np.hypot(rect['w'], rect['h'])
            else:
                x_min, y_min, x_max, y_max = rect
                cx       = (x_min + x_max) / 2.0
                cy       = (y_min + y_max) / 2.0
                r_approx = 0.5 * np.hypot(x_max - x_min, y_max - y_min)

            if np.min(np.linalg.norm(path_xy - np.array([cx, cy]), axis=1)) < r_approx + threat_dist:
                return True

        return False
        
    def _walls_to_circles(self):
        wall_obstacles = {'circles': [], 'rectangles': []}
        for wall in self.env_knowledge.get('walls', []):
    	    wall_obstacles['rectangles'].append(wall)
        return wall_obstacles
        
    def _merge_obstacles(self, sensed):   
        known = self.env_knowledge['obstacles']
        merged = {
            'circles':    known.get('circles',    []) + sensed.get('circles',    []),
            'rectangles': known.get('rectangles', []) + sensed.get('rectangles', []),
        }
        return merged


    def step(self, state, goal, sensed_obstacles):
        replanned_this_step = False

        # 1. Map management
        map_updated = self._update_map_knowledge(sensed_obstacles)

        # 2. Supervisory logic
        is_stalled   = self._check_stall_condition(state)
        needs_replan = is_stalled or (
            map_updated and self._new_obstacle_threatens_path(sensed_obstacles)
        )

        if needs_replan:
            success = self._trigger_replan(state[:2], goal)
            if success:
                replanned_this_step = True
                self.history_window.clear()
                self.local_planner.clear_warm_start()

        # 3. Reference generation
        N_horizon = self.local_planner.N
        reference = np.zeros((N_horizon + 1, 3))

        if len(self.current_global_path) > 0:
    	    distances   = np.linalg.norm(self.current_global_path[:, :2] - state[:2], axis=1)
    	    closest_idx = int(np.argmin(distances))
    	    self.path_index = max(self.path_index, closest_idx)

    	    path_stride = max(1, int(round(
    	        self.config['control']['v_max'] * self.local_planner.dt
    	        / self.path_resolution
    	    )))

    	    ref_indices = [
    	        min(self.path_index + k * path_stride, len(self.current_global_path) - 1)
    	        for k in range(N_horizon + 1)
    	    ]
    	    ref_window = self.current_global_path[ref_indices]

    	    reference[:, :2] = ref_window[:, :2]

    	    for k in range(N_horizon):
    	        diff = reference[k + 1, :2] - reference[k, :2]
    	        if np.linalg.norm(diff) > 1e-3:
     	            reference[k, 2] = np.arctan2(diff[1], diff[0])
            	else:
     	            reference[k, 2] = reference[max(k - 1, 0), 2]

    	    goal_diff = np.array(goal[:2]) - reference[-2, :2]
    	    if np.linalg.norm(goal_diff) > 1e-3:
                reference[-1, 2] = np.arctan2(goal_diff[1], goal_diff[0])
    	    else:
     	        reference[-1, 2] = reference[-2, 2]
     	        
    	    prev_theta = state[2]
    	    for k in range(N_horizon + 1):
    	        while reference[k, 2] - prev_theta > np.pi:
    	            reference[k, 2] -= 2 * np.pi
    	        while reference[k, 2] - prev_theta < -np.pi:
    	            reference[k, 2] += 2 * np.pi
    	        prev_theta = reference[k, 2]

        else:
    	    reference[:, :2] = state[:2]
    	    reference[:, 2]  = state[2]

        u_opt, x_pred, slack_vals = self.local_planner.solve(
            state, reference, self._merge_obstacles(sensed_obstacles)
        )

        obs_models = self.local_planner._convert_obstacles_to_circles_vis(sensed_obstacles)

        penetration_flags = np.any(slack_vals > 1e-3, axis=1)  

        info = {
            'ref_path':          self.current_global_path.tolist() if len(self.current_global_path) > 0 else [],
            'mpc_path':          x_pred.tolist(),
            'known_obstacles':   self.env_knowledge['obstacles'],
            'obs_models':        obs_models,
            'replanned':         replanned_this_step,
            'slack_vals':        slack_vals.tolist(),
            'penetration_flags': penetration_flags.tolist(),
        }

        return u_opt, info


    def reset_mcr_memory(self):
        self.already_removed.clear()
