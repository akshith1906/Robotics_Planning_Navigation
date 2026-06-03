import argparse
import yaml
import numpy as np
import copy
from pathlib import Path
from src.planner import Planner
from utils import load_scenario
from visualize import visualize_results

def check_validity(path, bounds, walls, obstacles, robot_radius):
    if len(path) == 0:
        return False, 0, 0.0
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    length = np.sum(steps)
    path_pts = np.array(path)
    if len(path_pts) > 1:
        dense_pts = []
        for i in range(len(path_pts) - 1):
            p1, p2 = path_pts[i], path_pts[i+1]
            dist = np.linalg.norm(p2 - p1)
            num_pts = max(int(dist / 0.05), 2)
            dense_pts.extend(np.linspace(p1, p2, num_pts))
        eval_path = np.array(dense_pts)
    else:
        eval_path = path_pts
        
    path_x = eval_path[:, 0]
    path_y = eval_path[:, 1]
    
    if np.any(path_x < bounds[0]) or np.any(path_x > bounds[1]) or \
       np.any(path_y < bounds[2]) or np.any(path_y > bounds[3]):
        return False, 0, length

    for w in walls:
        cx, cy, w_w, w_h, angle = w
        dx = path_x - cx
        dy = path_y - cy
        cos_a = np.cos(-angle)
        sin_a = np.sin(-angle)
        lx = dx * cos_a - dy * sin_a
        ly = dx * sin_a + dy * cos_a
        dist_x = np.maximum(0, np.abs(lx) - w_w / 2.0)
        dist_y = np.maximum(0, np.abs(ly) - w_h / 2.0)
        dist = np.sqrt(dist_x**2 + dist_y**2)
        if np.any(dist < (robot_radius - 1e-9)):
            return False, 0, length

    obstacle_violations = set()
    
    circles = obstacles.get('circles', [])
    for i, obs in enumerate(circles):
        c = np.array([obs['x'], obs['y']])
        r_eff = obs['r'] + robot_radius - 1e-9
        for j in range(len(path_pts) - 1):
            v = path_pts[j+1] - path_pts[j]
            v_sq = np.dot(v, v)
            t = np.clip(np.dot(c - path_pts[j], v) / v_sq, 0, 1) if v_sq > 0 else 0
            if np.linalg.norm(path_pts[j] + t * v - c) < r_eff:
                obstacle_violations.add(f"c_{i}")
                break

    rects = obstacles.get('rectangles', [])
    for i, r in enumerate(rects):
        cx, cy, w, h, angle = r['cx'], r['cy'], r['w'], r['h'], r['angle']
        cos_a, sin_a = np.cos(-angle), np.sin(-angle)
        for j in range(len(path_pts) - 1):
            p1, p2 = path_pts[j], path_pts[j+1]
            num_samples = max(2, int(np.linalg.norm(p2 - p1) / 0.05))
            for pt in np.linspace(p1, p2, num_samples):
                dx, dy = pt[0] - cx, pt[1] - cy
                lx, ly = dx * cos_a - dy * sin_a, dx * sin_a + dy * cos_a
                dist = np.sqrt(max(0, abs(lx) - w/2)**2 + max(0, abs(ly) - h/2)**2)
                if dist < robot_radius - 1e-9:
                    obstacle_violations.add(f"r_{i}")
                    break
            if f"r_{i}" in obstacle_violations: break
            
    return True, len(obstacle_violations), length

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=str, default='all')
    args = parser.parse_args()

    script_dir = Path(__file__).parent.resolve()
    
    with open(script_dir / "config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    planner = Planner(config)
    data_dir = script_dir / "data"
    
    if args.scene == 'all':
        yaml_files = [f.stem for f in data_dir.glob("*.yaml")]
        env_files = [f.stem for f in data_dir.glob("*.env")]
        scene_files = sorted(list(set(yaml_files + env_files)))
    else:
        scene_files = [args.scene]

    waypoints = config.get('waypoints', [])
    
    for scene_name in scene_files:
        print(f"\nRunning Scenario: {scene_name}")
        scenario_data = load_scenario(scene_name, str(data_dir))
        
        full_path, accumulated_hits, all_graphs = [], set(), []
        hits_per_segment, segment_lengths = [], []
        final_obs_models = None

        for i in range(len(waypoints) - 1):
            seg_start, seg_goal = waypoints[i], waypoints[i+1]
            print(f"  Planning Segment {i+1}: {seg_start} -> {seg_goal}")
            
            prev_removed = accumulated_hits.copy()
            path, graph, hits, obs_models = planner.plan(scenario_data, seg_start, seg_goal, accumulated_hits)
            
            if not path: 
                print(f"    ❌ Planner failed to find a path for Segment {i+1}.")
                break
                
            seg_valid, _, _ = check_validity(
                np.array(path), scenario_data['bounds'], scenario_data['walls'], 
                scenario_data['obstacles'], config['robot']['radius']
            )
            
            if not seg_valid:
                print(f"    ❌ Segment {i+1} path violates hard constraints (Walls/Bounds)!")
                
            if i == 0: full_path.extend(path)
            else: full_path.extend(path[1:])
            
            new_hits = set(hits) - accumulated_hits
            hits_per_segment.append({'new': new_hits, 'prev': prev_removed})
            segment_lengths.append(len(path))
            accumulated_hits.update(hits)
            all_graphs.append(graph)
            final_obs_models = obs_models

            seg_cfg = copy.deepcopy(config)
            seg_cfg['settings']['save_animation'] = False
            visualize_results(scene_name, scenario_data, seg_cfg, path, graph, list(new_hits), obs_models, i+1, list(prev_removed))

        valid_hard, total_hits, total_len = check_validity(np.array(full_path), scenario_data['bounds'], scenario_data['walls'], scenario_data['obstacles'], config['robot']['radius'])
        
        if valid_hard and full_path:
            print(f"  Status: ✅ Success (Length: {total_len:.2f}, Obstacles Penetrated: {total_hits})")
        else:
            print("  Status: ❌ Failed (Final validation rejected trajectory)")
        
        if full_path:
            visualize_results(scene_name, scenario_data, config, full_path, all_graphs, obs_models=final_obs_models, 
                             summary_data={'hits': hits_per_segment, 'lengths': segment_lengths})

if __name__ == "__main__":
    main()