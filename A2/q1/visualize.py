import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.transforms import Affine2D
from matplotlib.collections import LineCollection
import numpy as np
from pathlib import Path
from matplotlib.animation import FuncAnimation

def visualize_results(case_name, scenario, global_config, path, graph=None, hit_indices=None, obs_models=None, segment_idx=None, already_removed=None, summary_data=None):
    bounds = scenario['bounds']
    if hit_indices is None: hit_indices = []
    if already_removed is None: already_removed = []
    map_width = bounds[1] - bounds[0]
    map_height = bounds[3] - bounds[2]
    
    fig_width = 8.0
    fig_height = fig_width * (map_height / map_width)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    r_bot = global_config['robot']['radius']
    
    for w in scenario['walls']:
        cx, cy, width, height, angle = w
        
        rect = patches.Rectangle((-width/2, -height/2), width, height, linewidth=1, edgecolor='k', facecolor='black', zorder=3)
        transform = Affine2D().rotate(angle).translate(cx, cy) + ax.transData
        rect.set_transform(transform)
        ax.add_patch(rect)
        
        rect_inf = patches.FancyBboxPatch(
            (-width/2, -height/2), width, height,
            boxstyle=f"round,pad={r_bot},rounding_size=0.1",
            linewidth=1, edgecolor='gray', facecolor='gray', alpha=0.2, linestyle='--', zorder=2
        )
        rect_inf.set_transform(transform)
        ax.add_patch(rect_inf)

    obs_data = scenario['obstacles']
    obs_patches = {}
    
    is_summary = (summary_data is not None)

    for i, obs in enumerate(obs_data.get('circles', [])):
        oid = f"c_{i}"
        f_col, e_col = "khaki", "darkgoldenrod"
        if not is_summary:
            if oid in already_removed: f_col, e_col = "lightblue", "cadetblue"
            elif oid in hit_indices: f_col, e_col = "salmon", "darkred"
        else:
            all_final_hits = set().union(*(s['new'] | s['prev'] for s in summary_data['hits']))
            if oid in all_final_hits: f_col, e_col = "lightblue", "cadetblue"
            
        circ = patches.Circle((obs['x'], obs['y']), obs['r'], facecolor=f_col, edgecolor=e_col, alpha=0.5, zorder=3)
        ax.add_patch(circ)
        obs_patches[oid] = circ
        ax.add_patch(patches.Circle((obs['x'], obs['y']), obs['r'] + r_bot, fill=False, edgecolor='red', alpha=0.1, linestyle='--', zorder=2))

    for i, r in enumerate(obs_data.get('rectangles', [])):
        oid = f"r_{i}"
        f_col, e_col = "khaki", "darkgoldenrod"
        if not is_summary:
            if oid in already_removed: f_col, e_col = "lightblue", "cadetblue"
            elif oid in hit_indices: f_col, e_col = "salmon", "darkred"
        else:
            all_final_hits = set().union(*(s['new'] | s['prev'] for s in summary_data['hits']))
            if oid in all_final_hits: f_col, e_col = "lightblue", "cadetblue"

        rect = patches.Rectangle((-r['w']/2, -r['h']/2), r['w'], r['h'], facecolor=f_col, edgecolor=e_col, alpha=0.5, zorder=3)
        t = Affine2D().rotate(r['angle']).translate(r['cx'], r['cy']) + ax.transData
        rect.set_transform(t)
        ax.add_patch(rect)
        obs_patches[oid] = rect
        inf = patches.FancyBboxPatch((-r['w']/2, -r['h']/2), r['w'], r['h'], edgecolor='red', alpha=0.1, fill=False, linestyle='--',
                                     boxstyle=f"round,pad={r_bot},rounding_size=0.1", zorder=2)
        inf.set_transform(t)
        ax.add_patch(inf)

    if obs_models:
        for model in obs_models:
            c, r = model['c'], model['r']
            ax.add_patch(patches.Circle((c[0], c[1]), r, color='black', fill=False, linestyle='--', linewidth=1.0, alpha=0.25, zorder=4))

    wp_list = global_config.get('waypoints', [])
    for wp in wp_list:
        ax.plot(wp[0], wp[1], 'ko', markersize=4, alpha=0.3, zorder=9)

    if graph is not None:
        if not isinstance(graph, list): graph = [graph]
        for g in graph:
            if len(g.get('nodes', [])) == 0: continue
            nodes = np.array(g['nodes'])
            edges = g.get('edges', [])
            
            s_alpha = 0.15 if is_summary else 0.05
            l_alpha = 0.08 if is_summary else 0.02
            l_width = 0.4 if is_summary else 0.2
            
            ax.scatter(nodes[:, 0], nodes[:, 1], c='k', s=2.0, alpha=s_alpha, zorder=5)
            
            segments = []
            for i, j in edges:
                if i < len(nodes) and j < len(nodes):
                    segments.append((nodes[i], nodes[j]))
            
            lc = LineCollection(segments, colors='k', linewidths=l_width, alpha=l_alpha, zorder=4)
            ax.add_collection(lc)

    if path is not None and len(path) > 0:
        start_pt = path[0]
        end_pt = path[-1]
    else:
        start_pt = wp_list[0] if wp_list else [0, 0]
        end_pt = wp_list[-1] if wp_list else [0, 0]

    ax.plot(start_pt[0], start_pt[1], 'go', markersize=10, label='Start', zorder=10)
    ax.plot(end_pt[0], end_pt[1], 'rX', markersize=10, label='Goal', zorder=10)

    ax.grid(True, alpha=0.3, zorder=1)
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect('equal', adjustable='box')

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "assets" / "results" / case_name
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if not is_summary:
        fname = f"seg_{segment_idx}.png"
        gif_name = f"seg_{segment_idx}.gif"
    else:
        fname = "final_path.png"
        gif_name = "final_animation.gif"

    if global_config['settings'].get('save_plot', True):
        static_line = None
        static_outline = None
        if path is not None and len(path) > 0:
            path_arr = np.array(path, dtype=float)
            static_outline, = ax.plot(path_arr[:, 0], path_arr[:, 1], color='navy', linewidth=2.5, zorder=11)
            static_line, = ax.plot(path_arr[:, 0], path_arr[:, 1], color='dodgerblue', linewidth=2, label='Path', zorder=12)
        plt.savefig(out_dir / fname, dpi=300, bbox_inches='tight')
        
        if static_line is not None:
            static_line.remove()
        if static_outline is not None:
            static_outline.remove()

    if global_config['settings'].get('save_animation', True) and path is not None and len(path) > 1:
        path_arr = np.array(path, dtype=float)
        dists = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(path_arr, axis=0), axis=1))))
        total_dist = dists[-1]
        
        num_frames = min(50, max(15, int(total_dist * 2)))
        interp_d = np.linspace(0, total_dist, num_frames)
        interp_x = np.interp(interp_d, dists, path_arr[:, 0])
        interp_y = np.interp(interp_d, dists, path_arr[:, 1])
        smooth_path = np.column_stack((interp_x, interp_y))

        robot_patch = patches.Circle((start_pt[0], start_pt[1]), r_bot, facecolor='dodgerblue', edgecolor='navy', alpha=0.8, linewidth=1, zorder=11)
        ax.add_patch(robot_patch)
        path_line, = ax.plot([], [], color='dodgerblue', linestyle='--', linewidth=1.5, alpha=0.4, zorder=4)

        seg_bounds = []
        if is_summary:
            cur = 0
            for ln in summary_data['lengths']:
                idx = min(cur + ln - 1, len(dists) - 1)
                seg_bounds.append(dists[idx])
                cur += ln - 1

        def update(frame):
            robot_patch.set_center((smooth_path[frame, 0], smooth_path[frame, 1]))
            path_line.set_data(smooth_path[:frame+1, 0], smooth_path[:frame+1, 1])
            if is_summary:
                f_dist, active_s = interp_d[frame], 0
                for b_idx, b_dist in enumerate(seg_bounds):
                    if f_dist <= b_dist + 1e-3:
                        active_s = b_idx
                        break
                
                active_data = summary_data['hits'][active_s]
                all_ever_hit = set().union(*(s['new'] | s['prev'] for s in summary_data['hits']))
                
                for oid in all_ever_hit:
                    if oid in obs_patches:
                        if oid in active_data['prev']:
                            obs_patches[oid].set_facecolor("lightblue")
                            obs_patches[oid].set_edgecolor("cadetblue")
                        elif oid in active_data['new']:
                            obs_patches[oid].set_facecolor("salmon")
                            obs_patches[oid].set_edgecolor("darkred")
                        else:
                            obs_patches[oid].set_facecolor("khaki")
                            obs_patches[oid].set_edgecolor("darkgoldenrod")

            return [robot_patch, path_line] + list(obs_patches.values())

        anim = FuncAnimation(fig, update, frames=num_frames, interval=100, blit=False)
        anim.save(str(out_dir / gif_name), writer='pillow', fps=10, dpi=60)

    plt.close()