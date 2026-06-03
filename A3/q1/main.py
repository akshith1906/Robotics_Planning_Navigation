import argparse
import yaml
import numpy as np
from utils import load_scene, check_arm_collision
from visualize import render_results
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent / "src"))
from planner import Planner


def validate_trajectory(trajectory, scene, config):
    obs = scene["obstacles"]
    gt_dist = scene.get("gt_dist", 0.0)

    l1 = config["robot"]["l1"]
    l2 = config["robot"]["l2"]
    target = np.array(config["mission"]["target_xy"])
    if trajectory is None or len(trajectory) == 0:
        return False, "Empty path", 0.0

    try:
        trajectory = np.array(trajectory, dtype=float)
        if trajectory.ndim != 2 or trajectory.shape[1] != 2:
            raise ValueError
    except ValueError:
        return False, "Invalid format. Expected list of [theta1, theta2]", 0.0

    if np.any(np.isnan(trajectory)):
        return False, "Trajectory contains NaN values", 0.0

    start_theta = np.array(config["mission"]["start_theta"])
    if np.linalg.norm(trajectory[0] - start_theta) > 1e-3:
        return False, "Trajectory does not begin at start_theta", 0.0

    last = trajectory[-1]
    ee_x = l1 * np.cos(last[0]) + l2 * np.cos(last[0] + last[1])
    ee_y = l1 * np.sin(last[0]) + l2 * np.sin(last[0] + last[1])
    if np.hypot(ee_x - target[0], ee_y - target[1]) > 0.05:
        return False, "Target not reached", 0.0
    total_dist = 0.0
    for i in range(len(trajectory) - 1):
        p1 = np.array(trajectory[i])
        p2 = np.array(trajectory[i + 1])
        diff = (p2 - p1 + np.pi) % (2 * np.pi) - np.pi
        total_dist += np.linalg.norm(diff)
        steps = max(2, int(np.linalg.norm(diff) / 0.001))
        for t in np.linspace(0, 1, steps):
            interp = p1 + t * diff
            if check_arm_collision(interp, l1, l2, obs) != -1:
                return (
                    False,
                    "Safety Violation: Path intersects obstacle between waypoints",
                    total_dist,
                )

    if gt_dist > 0 and total_dist > gt_dist + 0.01:
        return (
            False,
            f"Efficiency Violation: Path length {total_dist:.2f} > Optimal {gt_dist:.2f}",
            total_dist,
        )

    return True, "Success", total_dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=str, default="0")
    args = parser.parse_args()
    with open(Path(__file__).parent / "config.yaml", "r") as f:
        config = yaml.safe_load(f)
    scene_data = load_scene(args.scene, Path(__file__).parent / "data")
    planner = Planner(config)
    trajectory = planner.plan(scene_data["obstacles"])
    valid, msg, dist = validate_trajectory(trajectory, scene_data, config)
    print(f"Status: {msg}")
    print(f"Path Distance: {dist:.4f}")
    render_results(trajectory, scene_data["obstacles"], config, args.scene)


if __name__ == "__main__":
    main()
