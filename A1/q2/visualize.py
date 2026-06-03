"""
DO NOT MODIFY.
"""

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.transforms import Affine2D

from src.agent import AgentGeometry


def draw_rectangle(ax, cx, cy, width, height, angle, **kwargs):
    rect = patches.Rectangle(
        (-width / 2, -height / 2),
        width,
        height,
        **kwargs,
    )
    transform = Affine2D().rotate(angle).translate(cx, cy) + ax.transData
    rect.set_transform(transform)
    ax.add_patch(rect)
    return rect


def draw_robot(ax, x, y, theta, radius, **kwargs):
    circle = patches.Circle((x, y), radius, **kwargs)
    ax.add_patch(circle)

    dx = radius * np.cos(theta)
    dy = radius * np.sin(theta)
    ax.arrow(
        x,
        y,
        dx,
        dy,
        head_width=radius * 0.3,
        head_length=radius * 0.5,
        fc=kwargs.get("edgecolor", "black"),
        ec=kwargs.get("edgecolor", "black"),
    )


def render(results, save_path=None, max_frames=100):
    config = results["config"]
    trajectory = results["trajectory"]
    planned_trajectories = results["planned_trajectories"]
    obstacles_history = results["obstacles_history"]
    active_obs_history = results.get(
        "active_obs_history", [set()] * len(obstacles_history)
    )
    active_waypoint_history = results.get(
        "active_waypoint_history", [0] * len(trajectory)
    )
    waypoints = results["waypoints"]

    n_steps = len(trajectory) - 1
    if n_steps > max_frames:
        step_indices = np.linspace(0, n_steps - 1, max_frames, dtype=int)
    else:
        step_indices = np.arange(n_steps)

    fig, ax = plt.subplots(figsize=(6, 6))
    xlim = config["visualization"]["xlim"]
    ylim = config["visualization"]["ylim"]
    robot_radius = config["robot"]["radius"]
    collision_mode = config["obs_geometry"]
    n_circles = config["multi_circle"]["n_circles"]
    show_circles = config["visualization"].get("show_obstacles_circles", False)

    def animate(frame_idx):
        ax.clear()
        step = step_indices[frame_idx]

        state = trajectory[step]
        obstacles = obstacles_history[min(step, len(obstacles_history) - 1)]
        active_obs = active_obs_history[min(step, len(active_obs_history) - 1)]
        active_wp = active_waypoint_history[min(step, len(active_waypoint_history) - 1)]

        for i, obs in enumerate(obstacles):
            is_active = i in active_obs
            facecolor = "salmon" if is_active else "lightgray"
            edgecolor = "darkred" if is_active else "gray"
            alpha = 0.8 if is_active else 0.4

            draw_rectangle(
                ax,
                obs["cx"],
                obs["cy"],
                obs["width"],
                obs["height"],
                obs["angle"],
                facecolor=facecolor,
                edgecolor=edgecolor,
                alpha=alpha,
                linewidth=2 if is_active else 1,
            )

            if show_circles and is_active:
                circles = AgentGeometry.get_obstacle_model(
                    obs, collision_mode, n_circles
                )
                for cx, cy, r in circles:
                    circ = patches.Circle(
                        (cx, cy),
                        r,
                        facecolor="none",
                        edgecolor="red",
                        linestyle="--",
                        alpha=0.6,
                        linewidth=1.5,
                    )
                    ax.add_patch(circ)

        for i, wp in enumerate(waypoints):
            is_active_wp = i == active_wp
            color = "red" if is_active_wp else "gray"
            alpha = 1.0 if is_active_wp else 0.4
            markersize = 15 if is_active_wp else 10
            ax.plot(
                wp[0],
                wp[1],
                "x",
                color=color,
                markersize=markersize,
                markeredgewidth=3 if is_active_wp else 2,
                alpha=alpha,
            )

        traj_so_far = trajectory[: step + 1]
        ax.plot(
            traj_so_far[:, 0],
            traj_so_far[:, 1],
            "b-",
            linewidth=2,
            alpha=0.7,
            label="Trajectory",
        )

        if (
            step < len(planned_trajectories)
            and config["visualization"]["show_predictions"]
        ):
            planned = planned_trajectories[step]
            ax.plot(
                planned[0, :],
                planned[1, :],
                "g--",
                linewidth=1.5,
                alpha=0.6,
                label="Predicted",
            )

        draw_robot(
            ax,
            state[0],
            state[1],
            state[2],
            robot_radius,
            facecolor="dodgerblue",
            edgecolor="navy",
            alpha=0.8,
            linewidth=2,
        )

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")

    anim = FuncAnimation(
        fig, animate, frames=len(step_indices), interval=50, blit=False
    )

    if save_path:
        anim.save(
            save_path,
            writer="pillow",
            fps=15,
            dpi=75,
            savefig_kwargs={'facecolor': 'white'}
        )
        print(f"Saved output video to {save_path}.")

    if not save_path or results["config"]["visualization"].get("show_live", True):
        plt.show()

    plt.close(fig)


def plot_results(results, save_path=None):
    config = results["config"]
    trajectory = results["trajectory"]
    waypoints = results["waypoints"]
    obstacles_history = results["obstacles_history"]
    controls = results["controls"]
    solve_times = results.get("solve_times", [])

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    ax1 = axes[0]
    xlim = config["visualization"]["xlim"]
    ylim = config["visualization"]["ylim"]

    obstacles = obstacles_history[0]
    for obs in obstacles:
        draw_rectangle(
            ax1,
            obs["cx"],
            obs["cy"],
            obs["width"],
            obs["height"],
            obs["angle"],
            facecolor="lightcoral",
            edgecolor="darkred",
            alpha=0.6,
            linewidth=1.5,
        )

    for i, wp in enumerate(waypoints):
        ax1.plot(wp[0], wp[1], "x", color="red", markersize=12, markeredgewidth=2)

    ax1.plot(trajectory[:, 0], trajectory[:, 1], "b-", linewidth=2, label="Trajectory")
    ax1.plot(trajectory[0, 0], trajectory[0, 1], "ko", markersize=10, label="Start")
    ax1.plot(trajectory[-1, 0], trajectory[-1, 1], "k^", markersize=10, label="End")

    ax1.set_xlim(xlim)
    ax1.set_ylim(ylim)
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel("X [m]")
    ax1.set_ylabel("Y [m]")
    ax1.set_title("Trajectory")
    ax1.legend(loc="upper left")

    ax2 = axes[1]
    if len(controls) > 0:
        time = np.arange(len(controls)) * config["mpc"]["dt"]
        ax2.plot(time, controls[:, 0], "b-", linewidth=1.5, label="v [m/s]")
        ax2.plot(time, controls[:, 1], "r-", linewidth=1.5, label="omega [rad/s]")
        ax2.axhline(y=config["control"]["v_max"], color="b", linestyle="--", alpha=0.5)
        ax2.axhline(y=config["control"]["v_min"], color="b", linestyle="--", alpha=0.5)
        ax2.axhline(
            y=config["control"]["omega_max"], color="r", linestyle="--", alpha=0.5
        )
        ax2.axhline(
            y=-config["control"]["omega_max"], color="r", linestyle="--", alpha=0.5
        )

    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Control")
    ax2.set_title("Control Inputs")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    ax3 = axes[2]
    if len(solve_times) > 0:
        ax3.plot(solve_times, "k-", linewidth=1)
        ax3.axhline(
            y=np.mean(solve_times),
            color="r",
            linestyle="--",
            label=f"Mean: {np.mean(solve_times) * 1000:.2f} ms",
        )
        ax3.fill_between(
            range(len(solve_times)),
            0,
            solve_times,
            alpha=0.3,
        )

    ax3.set_xlabel("MPC Step")
    ax3.set_ylabel("Solve Time [s]")
    ax3.set_title("Solver Performance")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=80, bbox_inches="tight")
        print(f"Saved plot to {save_path}.")

    plt.close(fig)
