"""
DO NOT MODIFY.
"""

import numpy as np
from tqdm import tqdm

from src.kinematics import UnicycleKinematics
from src.mpc import UnicycleMPC
from src.agent import AgentGeometry, filter_nearest_obstacles


def compute_obstacle_state(obstacle, elapsed_time: float) -> dict:
    cx = obstacle.cx + obstacle.v * np.cos(obstacle.angle) * elapsed_time
    cy = obstacle.cy + obstacle.v * np.sin(obstacle.angle) * elapsed_time
    angle = obstacle.angle + obstacle.omega * elapsed_time

    return {
        "cx": cx,
        "cy": cy,
        "width": obstacle.width,
        "height": obstacle.height,
        "angle": angle,
        "v": obstacle.v,
        "omega": obstacle.omega,
    }


def run_simulation(config, obstacles):
    mpc = UnicycleMPC(config)
    dynamics = UnicycleKinematics(config["mpc"]["dt"])

    dt = config["mpc"]["dt"]
    goal_thresh = config["simulation"]["goal_threshold"]
    max_obs = config["mpc"]["max_obstacles"]
    mode = config["obs_geometry"]
    n_circles = config["multi_circle"]["n_circles"]

    state = np.array(config["start_pose"])
    waypoints = [np.array(wp) for wp in config["waypoints"]]
    wp_idx, wp_reached = 0, 0

    init_obs = [compute_obstacle_state(o, 0) for o in obstacles]
    _, init_active = filter_nearest_obstacles(state[:2], init_obs, max_obs)

    trajectory = [state.copy()]
    controls = []
    planned_trajectories = []
    obstacles_history = [init_obs]
    active_obs_history = [init_active]
    active_wp_history = [0]
    solve_times = []

    for step in tqdm(range(300)):
        if wp_idx >= len(waypoints):
            print(f"All waypoints reached at step {step}")
            break

        goal = waypoints[wp_idx]

        if np.linalg.norm(state[:2] - goal[:2]) < goal_thresh:
            print(f"  Waypoint {wp_idx + 1} reached at step {step}")
            wp_reached += 1
            wp_idx += 1
            if wp_idx >= len(waypoints):
                print(f"All waypoints reached at step {step}")
                break
            goal = waypoints[wp_idx]

        elapsed = (step + 1) * dt
        current_obstacles = [compute_obstacle_state(o, elapsed) for o in obstacles]

        nearest_obs, active_indices = filter_nearest_obstacles(
            state[:2], current_obstacles, max_obs
        )

        obstacle_circles = []
        for obs in nearest_obs:
            for circle in AgentGeometry.get_obstacle_model(obs, mode, n_circles):
                obstacle_circles.append(
                    {
                        "cx": circle[0],
                        "cy": circle[1],
                        "radius": circle[2],
                        "v": obs["v"],
                        "angle": obs["angle"],
                    }
                )

        X_pred, U_pred, solve_time = mpc.solve(state, goal, obstacle_circles)
        solve_times.append(solve_time)
        planned_trajectories.append(X_pred.copy())

        control = U_pred[:, 0]
        controls.append(control.copy())
        state = dynamics(state, control)
        trajectory.append(state.copy())

        obstacles_history.append(current_obstacles)
        active_obs_history.append(active_indices)
        active_wp_history.append(wp_idx)

    print(f"Simulation ended. Steps: {len(trajectory) - 1}")

    return {
        "config": config,
        "trajectory": np.array(trajectory),
        "controls": np.array(controls) if controls else np.array([]),
        "planned_trajectories": planned_trajectories,
        "obstacles_history": obstacles_history,
        "active_obs_history": active_obs_history,
        "active_waypoint_history": active_wp_history,
        "waypoints": waypoints,
        "waypoints_reached": wp_reached,
        "avg_solve_time": np.mean(solve_times) if solve_times else 0,
        "solve_times": solve_times,
    }
