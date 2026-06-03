"""
DO NOT MODIFY.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.runner import calc_obstacle_trajectory, execute_step
from utils import load_obstacles

from q2.src.collision_cone import update_obstacles_vo


class _Cfg:
    def __init__(self, d: dict):
        for k, v in d.items():
            setattr(self, k, v)

        self.map_bounds = tuple(self.map_bounds)
        self.v_bounds = tuple(self.v_bounds)
        self.omega_bounds = tuple(self.omega_bounds)
        self.a_bounds = tuple(self.a_bounds)
        self.alpha_bounds = tuple(self.alpha_bounds)
        self.sigma = tuple(self.sigma)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _update_goals(cfg, goals: list) -> None:
    lo, hi = cfg.map_bounds
    for g in goals:
        g["pos"] += g["vel"] * cfg.dt
        for ax in (0, 1):
            if g["pos"][ax] < lo + 1:
                g["pos"][ax] = lo + 1
                g["vel"][ax] *= -1
            elif g["pos"][ax] > hi - 1:
                g["pos"][ax] = hi - 1
                g["vel"][ax] *= -1


def run_simulation(config: dict, data_dir: str) -> dict:
    cfg = _Cfg(config)
    np.random.seed(0)

    obstacles = load_obstacles(data_dir)
    goals = [
        {"pos": np.random.uniform(2, 28, 2), "vel": np.random.uniform(-0.5, 0.5, 2)}
        for _ in range(5)
    ]

    state = torch.tensor(cfg.start_pose, device=cfg.device, dtype=torch.float32)
    U_nom = torch.zeros(cfg.N, 2, device=cfg.device)

    hist_traj = [state.cpu().numpy().copy()]
    hist_ctrl = []
    hist_obs = [list(obstacles)]
    hist_goals = [[g["pos"].copy() for g in goals]]
    hist_plans = []
    hist_candidates = []

    goal_i = 0
    wp_reached = 0

    print(f"Device: {cfg.device}")

    for step in tqdm(
        range(cfg.max_steps), desc=f"Running Simulation (max {cfg.max_steps} steps)"
    ):
        if goal_i >= len(goals):
            print(f"All goals reached at step {step}!")
            break

        _update_goals(cfg, goals)
        obstacles = update_obstacles_vo(cfg, obstacles)
        obs_pos, obs_rad = calc_obstacle_trajectory(cfg, obstacles, cfg.device)

        state, U_nom, action, opt_xy, candidates = execute_step(
            cfg, state, U_nom, goals[goal_i], obs_pos, obs_rad
        )

        if (
            np.linalg.norm(state[:2].cpu().numpy() - goals[goal_i]["pos"])
            < cfg.goal_reach
        ):
            print(f"\tGoal {goal_i + 1} reached at step {step}.")
            wp_reached += 1
            goal_i += 1
            U_nom[:] = 0.0

        hist_traj.append(state.cpu().numpy().copy())
        hist_ctrl.append(action.cpu().numpy().copy())
        hist_obs.append(list(obstacles))
        hist_goals.append([g["pos"].copy() for g in goals])
        hist_plans.append(opt_xy)
        hist_candidates.append(candidates)

    print(
        f"\nSimulation ended. Steps: {len(hist_traj) - 1}, goals reached: {wp_reached}/{len(goals)}"
    )

    return {
        "config": config,
        "trajectory": np.array(hist_traj),
        "controls": np.array(hist_ctrl) if hist_ctrl else np.zeros((0, 2)),
        "obstacles_history": hist_obs,
        "goals_history": hist_goals,
        "plans": hist_plans,
        "candidates": hist_candidates,
        "n_goals": len(goals),
        "wp_reached": wp_reached,
    }
