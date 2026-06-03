"""
DO NOT MODIFY THIS FILE.
"""

import os
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


def render(config, trajectory):
    start_pose = config["start_pose"]
    goal_pose = config["goal_pose"]
    obstacles = config["obstacles"]
    rod_length = config["rod"]["length"]
    output = config["output"]

    output_path = Path.cwd().parent / "assets" / "results"
    os.makedirs(output_path, exist_ok=True)

    N = trajectory.shape[1] - 1

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(-1.2, 1.5)
    ax.set_ylim(-1.0, 1.5)
    ax.set_aspect("equal")

    for obs in obstacles:
        circle = patches.Circle((obs[0], obs[1]), obs[2], color="C10", alpha=0.3)
        ax.add_patch(circle)

    ax.plot(start_pose[0], start_pose[1], "go", markersize=10, label="Start")
    ax.plot(goal_pose[0], goal_pose[1], "rX", markersize=10, label="Goal")

    (rod_line,) = ax.plot([], [], "k-", linewidth=4, alpha=0.8)
    (trace,) = ax.plot([], [], "k-", linewidth=2, alpha=0.3)

    ax.legend(loc="upper left")

    def draw_rod(x, y, th):
        dx = (rod_length / 2) * np.cos(th)
        dy = (rod_length / 2) * np.sin(th)
        return [x - dx, x + dx], [y - dy, y + dy]

    def update(frame):
        x, y, th = trajectory[:, frame]
        rod_x, rod_y = draw_rod(x, y, th)
        rod_line.set_data(rod_x, rod_y)
        trace.set_data(trajectory[0, : frame + 1], trajectory[1, : frame + 1])
        return rod_line, trace

    anim = FuncAnimation(fig, update, frames=N + 1, interval=100, blit=True)

    if output["save"]:
        base_name = Path(output["fname"]).stem

        gif_path = output_path / f"{base_name}.gif"
        anim.save(str(gif_path), writer="pillow", fps=15)
        print(f"Animation saved to: {gif_path}")

    plt.show()
