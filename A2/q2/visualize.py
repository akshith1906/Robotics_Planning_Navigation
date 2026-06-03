"""
DO NOT MODIFY THIS FILE.
Hybrid style: Assignment 1 (MPC Diagnostics) + Assignment 2 (C-Space & Hierarchical Planning).
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.transforms import Affine2D
import numpy as np
from pathlib import Path
from matplotlib.animation import FuncAnimation

def draw_rectangle(ax, cx, cy, width, height, angle, **kwargs):
    rect = patches.Rectangle((-width / 2, -height / 2), width, height, **kwargs)
    transform = Affine2D().rotate(angle).translate(cx, cy) + ax.transData
    rect.set_transform(transform)
    ax.add_patch(rect)
    return rect

def draw_robot(ax, x, y, theta, radius, **kwargs):
    circle = patches.Circle((x, y), radius, **kwargs)
    ax.add_patch(circle)
    dx, dy = radius * np.cos(theta), radius * np.sin(theta)
    ax.arrow(x, y, dx, dy, head_width=radius * 0.3, head_length=radius * 0.5,
             fc="navy", ec="navy", zorder=5)

def render_results(case_name, results):
    config = results["config"]
    trajectory = results["trajectory"]
    history = results["history"]
    true_env = results["true_env"]
    waypoints = results["waypoints"]
    r_bot = config["robot"]["radius"]
    
    n_steps = len(trajectory) - 1
    max_frames = 100
    step_indices = np.linspace(0, n_steps - 1, max_frames, dtype=int) if n_steps > max_frames else np.arange(n_steps)

    fig, ax = plt.subplots(figsize=(7, 7))
    xlim, ylim = true_env["bounds"][0:2], true_env["bounds"][2:4]

    def animate(frame_idx):
        ax.clear()
        step = step_indices[frame_idx]
        state = trajectory[step]
        for w in true_env['walls']:
            draw_rectangle(ax, w[0], w[1], w[2], w[3], w[4], facecolor="black", zorder=4)
            inf_w, inf_h = w[2] + 2*r_bot, w[3] + 2*r_bot
            draw_rectangle(ax, w[0], w[1], inf_w, inf_h, w[4], facecolor="gray", alpha=0.15, zorder=1)
        known = history['known_obstacles'][step]
        for o in known.get('circles', []):
            ax.add_patch(patches.Circle((o['x'], o['y']), o['r'], facecolor="salmon", edgecolor="darkred", alpha=0.6, zorder=3))
        for r in known.get('rectangles', []):
            draw_rectangle(ax, r['cx'], r['cy'], r['w'], r['h'], r['angle'], facecolor="salmon", edgecolor="darkred", alpha=0.6, zorder=3)
        if config.get('visualization', {}).get('show_obstacles_circles', True):
            models = history.get('obs_models', [[]])[step]
            for m in models:
                ax.add_patch(patches.Circle((m['c'][0], m['c'][1]), m['r'], facecolor="none", 
                                      edgecolor="red", linestyle="--", alpha=0.4, linewidth=1, zorder=2))
        for i, wp in enumerate(waypoints):
            is_target = np.array_equal(wp, history['ref_paths'][step][-1] if history['ref_paths'][step] else [])
            color = "red" if is_target else "green" if i == 0 else "gray"
            ax.plot(wp[0], wp[1], "x", color=color, markersize=12, markeredgewidth=2, alpha=0.7, zorder=5)
        ref_path = np.array(history['ref_paths'][step])
        if ref_path.ndim == 2 and len(ref_path) > 0:
            ax.plot(ref_path[:, 0], ref_path[:, 1], "g--", linewidth=1.2, alpha=0.6, label="PRM Path")
        mpc_path = np.array(history['mpc_paths'][step])
        if mpc_path.ndim == 2 and len(mpc_path) > 0:
            ax.plot(mpc_path[:, 0], mpc_path[:, 1], "g-", linewidth=1.8, alpha=0.9, label="MPC Horizon")
        ax.plot(trajectory[:step+1, 0], trajectory[:step+1, 1], "b-", linewidth=2, alpha=0.4)
        draw_robot(ax, state[0], state[1], state[2], r_bot, facecolor="dodgerblue", edgecolor="navy", alpha=0.8, linewidth=2, zorder=6)
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
        ax.grid(True, alpha=0.2)
        ax.set_title(f"Step {step}: Hierarchical Nav ({case_name})")
    anim = FuncAnimation(fig, animate, frames=len(step_indices), interval=100)
    out_dir = Path(config['settings']['output_dir'])
    case_dir = out_dir / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    anim.save(str(case_dir / f"q2_{case_name}.gif"), writer="pillow", fps=10)
    plt.close(fig)
    plot_results(results, save_path=str(case_dir / f"q2_{case_name}_plots.png"))

def plot_results(results, save_path=None):
    config = results["config"]
    trajectory = results["trajectory"]
    waypoints = results["waypoints"]
    true_env = results["true_env"]
    solve_times = results.get("solve_times", [])

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    ax1 = axes[0]
    for w in true_env['walls']:
        draw_rectangle(ax1, w[0], w[1], w[2], w[3], w[4], facecolor="black", alpha=1.0)
    for i, wp in enumerate(waypoints):
        ax1.plot(wp[0], wp[1], "x", color="red", markersize=12, markeredgewidth=2)
    
    ax1.plot(trajectory[:, 0], trajectory[:, 1], "b-", linewidth=2, label="Actual Path")
    ax1.plot(trajectory[0, 0], trajectory[0, 1], "ko", markersize=10, label="Start")
    ax1.set_xlim(true_env["bounds"][0:2]); ax1.set_ylim(true_env["bounds"][2:4])
    ax1.set_aspect("equal"); ax1.set_title("Mission Summary")

    ax2 = axes[1]
    dt = config['mpc_fixed']['dt']
    v_profile = np.sqrt(np.diff(trajectory[:, 0])**2 + np.diff(trajectory[:, 1])**2) / dt
    time = np.arange(len(v_profile)) * dt
    ax2.plot(time, v_profile, "b-", label="v [m/s]")
    ax2.axhline(y=config["control"]["v_max"], color="b", linestyle="--", alpha=0.5)
    ax2.set_title("Velocity Profile"); ax2.set_xlabel("Time [s]"); ax2.legend()

    ax3 = axes[2]
    times = solve_times if solve_times else [results['avg_mpc_solve_time']] * len(trajectory)
    ax3.plot(times, "k-", linewidth=1)
    ax3.axhline(y=np.mean(times), color="r", linestyle="--", label=f"Mean: {np.mean(times) * 1000:.1f} ms")
    ax3.set_title("Solver Performance"); ax3.set_ylabel("Solve Time [s]"); ax3.legend()

    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=100)
    plt.close(fig)