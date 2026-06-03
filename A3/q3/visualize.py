"""
DO NOT MODIFY.
"""

import math

import matplotlib.animation as animation
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


def _draw_robot(ax, x, y, theta, radius, **kwargs):
    circle = mpatches.Circle((x, y), radius, **kwargs)
    ax.add_patch(circle)
    dx = radius * math.cos(theta)
    dy = radius * math.sin(theta)
    ax.arrow(
        x,
        y,
        dx,
        dy,
        head_width=radius * 0.4,
        head_length=radius * 0.5,
        fc=kwargs.get("edgecolor", "black"),
        ec=kwargs.get("edgecolor", "black"),
    )


def render(results: dict, save_path: str = None) -> None:
    config = results["config"]
    trajectory = results["trajectory"]
    hist_obs = results["obstacles_history"]
    hist_goals = results["goals_history"]
    hist_plans = results["plans"]
    hist_candidates = results["candidates"]
    n_goals = results["n_goals"]

    vis = config.get("visualization", {})
    xlim = vis.get("xlim", [0.0, 30.0])
    ylim = vis.get("ylim", [0.0, 30.0])
    interval = vis.get("interval", 80)
    fps = vis.get("fps", 12)
    robot_radius = config.get("robot_radius", 0.5)
    goal_reach = config.get("goal_reach", 0.8)

    n_steps = len(trajectory) - 1
    max_frames = 500
    step_indices = (
        np.linspace(0, n_steps - 1, max_frames, dtype=int)
        if n_steps > max_frames
        else np.arange(n_steps)
    )

    fig, ax = plt.subplots(figsize=(8, 8))

    def _animate(frame_idx):
        ax.clear()
        step = step_indices[frame_idx]
        state_arr = trajectory[step]
        obs_list = hist_obs[min(step, len(hist_obs) - 1)]
        goal_list = hist_goals[min(step, len(hist_goals) - 1)]

        passed = 0
        for i in range(1, step + 1):
            if passed < n_goals:
                dist = np.linalg.norm(trajectory[i][:2] - hist_goals[i][passed])
                if dist < goal_reach:
                    passed += 1
        active_wp = min(passed, n_goals - 1)

        for obs in obs_list:
            circle = mpatches.Circle(
                (obs["cx"], obs["cy"]),
                obs["radius"],
                facecolor="salmon",
                edgecolor="darkred",
                alpha=0.7,
                linewidth=1.5,
            )
            ax.add_patch(circle)

        for i, g in enumerate(goal_list):
            is_active = (i == active_wp) and (passed < n_goals)
            color = "red" if is_active else ("gray" if i < active_wp else "orange")
            alpha = 1.0 if is_active else 0.4
            ax.plot(
                g[0],
                g[1],
                "x",
                color=color,
                markersize=14 if is_active else 10,
                markeredgewidth=3 if is_active else 2,
                alpha=alpha,
                zorder=5,
            )

        if step < len(hist_candidates):
            for traj_np in hist_candidates[step]:
                ax.plot(
                    traj_np[:, 0],
                    traj_np[:, 1],
                    color="cornflowerblue",
                    alpha=0.35,
                    linewidth=1.2,
                    zorder=2,
                )

        if step < len(hist_plans):
            opt = hist_plans[step]
            ax.plot(
                opt[:, 0],
                opt[:, 1],
                "g--",
                linewidth=2.0,
                alpha=0.85,
                label="Planned",
                zorder=3,
            )

        ax.plot(
            trajectory[: step + 1, 0],
            trajectory[: step + 1, 1],
            "b-",
            linewidth=2,
            alpha=0.8,
            label="Samples",
            zorder=4,
        )

        _draw_robot(
            ax,
            state_arr[0],
            state_arr[1],
            state_arr[2],
            robot_radius,
            facecolor="dodgerblue",
            edgecolor="navy",
            alpha=0.9,
            linewidth=2,
            zorder=6,
        )

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_title(f"Step {step} | Goal {min(passed + 1, n_goals)}/{n_goals}")
        ax.legend(loc="upper left", fontsize=8)

    anim_obj = animation.FuncAnimation(
        fig, _animate, frames=len(step_indices), interval=interval, blit=False
    )

    if save_path:
        print("Saving animation ...")
        anim_obj.save(
            save_path,
            writer="pillow",
            fps=fps,
            dpi=80,
            savefig_kwargs={"facecolor": "white"},
        )
        print(f"Saved to {save_path}")
    else:
        plt.show()

    plt.close(fig)
