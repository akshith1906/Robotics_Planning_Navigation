import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from pathlib import Path
from utils import check_arm_collision


def render_results(trajectory, scene, config, scene_name):
    l1, l2 = config["robot"]["l1"], config["robot"]["l2"]
    target = config["mission"]["target_xy"]
    script_dir = Path(__file__).parent.resolve()
    out_dir = (script_dir / config["settings"]["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = plt.colormaps["tab10"].resampled(max(len(scene), 1)).colors
    res = 250
    cspace = np.ones((res, res, 3))
    t1 = np.linspace(-np.pi, np.pi, res)
    t2 = np.linspace(-np.pi, np.pi, res)
    for i in range(res):
        for j in range(res):
            obs_idx = check_arm_collision((t1[i], t2[j]), l1, l2, scene)
            if obs_idx != -1:
                cspace[j, i] = colors[obs_idx % 10][:3]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    dense_traj = []
    if trajectory:
        for i in range(len(trajectory) - 1):
            p1, p2 = np.array(trajectory[i]), np.array(trajectory[i + 1])
            diff = (p2 - p1 + np.pi) % (2 * np.pi) - np.pi
            steps = max(2, int(np.linalg.norm(diff) * 20))
            for t in np.linspace(0, 1, steps, endpoint=False):
                pt = p1 + t * diff
                dense_traj.append(((pt + np.pi) % (2 * np.pi)) - np.pi)
        dense_traj.append(((np.array(trajectory[-1]) + np.pi) % (2 * np.pi)) - np.pi)

    def update(frame):
        ax1.clear()
        ax2.clear()
        ax1.set_xlim(-4, 4)
        ax1.set_ylim(-4, 4)
        ax1.set_aspect("equal", adjustable="box")
        ax1.grid(True)
        for i, poly in enumerate(scene):
            pts = np.array(poly)
            ax1.fill(pts[:, 0], pts[:, 1], color=colors[i % 10], alpha=0.6)
            ax1.plot(pts[:, 0], pts[:, 1], "k-", linewidth=1)
        ax1.plot(target[0], target[1], "rx", markersize=10)
        if dense_traj:
            th = dense_traj[min(frame, len(dense_traj) - 1)]
            x1 = l1 * np.cos(th[0])
            y1 = l1 * np.sin(th[0])
            x2 = x1 + l2 * np.cos(th[0] + th[1])
            y2 = y1 + l2 * np.sin(th[0] + th[1])
            ax1.plot([0, x1], [0, y1], "b-", linewidth=4)
            ax1.plot([x1, x2], [y1, y2], "g-", linewidth=4)
        ax2.imshow(
            cspace, extent=[-np.pi, np.pi, -np.pi, np.pi], origin="lower", alpha=0.8
        )
        ax2.set_xlim(-np.pi, np.pi)
        ax2.set_ylim(-np.pi, np.pi)
        ax2.set_aspect("equal", adjustable="box")
        if dense_traj:
            curr_idx = min(frame, len(dense_traj) - 1)
            traj_np = np.array(dense_traj[: curr_idx + 1])
            for i in range(len(traj_np) - 1):
                p1, p2 = traj_np[i], traj_np[i + 1]
                if np.linalg.norm(p2 - p1) < 1.0:
                    ax2.plot([p1[0], p2[0]], [p1[1], p2[1]], "b-", linewidth=2)
            ax2.plot(
                dense_traj[curr_idx][0], dense_traj[curr_idx][1], "ro", markersize=5
            )

    anim = FuncAnimation(
        fig, update, frames=len(dense_traj) if dense_traj else 1, interval=40
    )
    anim.save(str(out_dir / f"{scene_name}.gif"), writer="pillow", fps=10)
    plt.close()
