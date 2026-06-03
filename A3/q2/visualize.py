"""
DO NOT MODIFY.
"""

import matplotlib.animation as animation
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


def render(results: dict, save_path: str = None) -> None:
    config = results["config"]
    history = results["obstacles_history"]
    vis = config.get("visualization", {})

    xlim = vis.get("xlim", [0.0, 30.0])
    ylim = vis.get("ylim", [0.0, 30.0])
    interval = vis.get("interval", 80)
    fps = vis.get("fps", 12)

    n_steps = len(history) - 1
    max_frames = 400
    step_indices = (
        np.linspace(0, n_steps - 1, max_frames, dtype=int)
        if n_steps > max_frames
        else np.arange(n_steps)
    )

    fig, ax = plt.subplots(figsize=(8, 8))

    def _animate(frame_idx):
        ax.clear()
        step = step_indices[frame_idx]
        obs_list = history[step]

        for obs in obs_list:
            circle = mpatches.Circle(
                (obs["cx"], obs["cy"]),
                obs["radius"],
                facecolor="salmon",
                edgecolor="darkred",
                alpha=0.75,
                linewidth=1.5,
            )
            ax.add_patch(circle)

            dx = obs["speed"] * np.cos(obs["angle"]) * 3.0
            dy = obs["speed"] * np.sin(obs["angle"]) * 3.0
            if abs(dx) > 1e-4 or abs(dy) > 1e-4:
                ax.arrow(
                    obs["cx"],
                    obs["cy"],
                    dx,
                    dy,
                    head_width=0.35,
                    head_length=0.25,
                    fc="darkred",
                    ec="darkred",
                    alpha=0.6,
                    length_includes_head=True,
                )

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_title(f"Step {step}")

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
