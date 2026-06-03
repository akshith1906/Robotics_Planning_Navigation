"""
DO NOT MODIFY THIS FILE.
"""
import numpy as np
from tqdm import tqdm
from time import time
import copy
from src.supervisor import Supervisor

def simulate_sensor(state, true_obstacles, sensor_range):
    """Returns obstacles within the sensor range using accurate distance checks."""
    sensed = {'circles': [], 'rectangles': []}
    rx, ry = state[0], state[1]
    
    for obs in true_obstacles.get('circles', []):
        dist_to_center = np.hypot(rx - obs['x'], ry - obs['y'])
        if (dist_to_center - obs['r']) <= sensor_range:
            sensed['circles'].append(obs)
            
    for obs in true_obstacles.get('rectangles', []):
        cx, cy, w, h, a = obs['cx'], obs['cy'], obs['w'], obs['h'], obs['angle']
        dx, dy = rx - cx, ry - cy
        cos_a, sin_a = np.cos(-a), np.sin(-a)
        lx, ly = dx * cos_a - dy * sin_a, dx * sin_a + dy * cos_a
        dist_x = max(0, abs(lx) - w/2)
        dist_y = max(0, abs(ly) - h/2)
        dist_to_edge = np.hypot(dist_x, dist_y)
        
        if dist_to_edge <= sensor_range:
            sensed['rectangles'].append(obs)
    return sensed

def check_hard_collision(state, walls, r_bot):
    """Checks for intersection with immutable wall infrastructure."""
    rx, ry = state[0], state[1]
    for w in walls:
        cx, cy, w_w, w_h, angle = w
        dx, dy = rx - cx, ry - cy
        ca, sa = np.cos(-angle), np.sin(-angle)
        lx, ly = dx * ca - dy * sa, dx * sa + dy * ca
        dist = np.sqrt(max(0, abs(lx) - w_w/2)**2 + max(0, abs(ly) - w_h/2)**2)
        if dist < (r_bot - 1e-5): return True
    return False

def run_simulation(config, true_env):
    waypoints = config.get('waypoints', [])
    if not waypoints or len(waypoints) < 2:
        raise ValueError("Mission Error: config.yaml needs at least 2 waypoints (Start, Goal 1, ...)")
    
    start_pos = waypoints[0]
    start = np.array([start_pos[0], start_pos[1], 0.0])
    current_wp_idx = 1
    
    initial_knowledge = copy.deepcopy(true_env)
    initial_knowledge['obstacles'] = {'circles': [], 'rectangles': []}
    initial_knowledge['start'] = list(start_pos)
    initial_knowledge['goal'] = list(waypoints[current_wp_idx])
    
    supervisor = Supervisor(config, initial_knowledge)
    
    state = start.copy()
    trajectory, controls, mpc_solve_times = [state.copy()], [], []
    history = {'ref_paths': [], 'mpc_paths': [], 'known_obstacles':[], 'replans':[]}
    
    dt = config['mpc_fixed']['dt']
    success = False

    print(f"Mission Start: {len(waypoints)-1} goals to reach.")

    for step in tqdm(range(config['simulation']['max_steps'])):
        target_goal = np.array(waypoints[current_wp_idx])
        
        if np.linalg.norm(state[:2] - target_goal) < config['simulation']['goal_threshold']:
            print(f"\n🚩 Goal {current_wp_idx} reached at step {step}!")
            current_wp_idx += 1
            if current_wp_idx >= len(waypoints):
                success = True
                break
            target_goal = np.array(waypoints[current_wp_idx])

        sensed = simulate_sensor(state, true_env['obstacles'], config['sensor']['range'])
        
        t0 = time()
        control, info = supervisor.step(state, target_goal, sensed)
        mpc_solve_times.append(time() - t0)
        
        history['ref_paths'].append(info.get('ref_path', []))
        history['mpc_paths'].append(info.get('mpc_path', []))
        history['known_obstacles'].append(copy.deepcopy(info.get('known_obstacles', [])))
        history['replans'].append(info.get('replanned', False))
        if 'obs_models' not in history: history['obs_models'] = []
        history['obs_models'].append(info.get('obs_models', [])) 
        
        state[0] += control[0] * np.cos(state[2]) * dt
        state[1] += control[0] * np.sin(state[2]) * dt
        state[2] += control[1] * dt
        trajectory.append(state.copy())
        
        if check_hard_collision(state, true_env['walls'], config['robot']['radius']):
            print(f"\n💥 CRASH! Robot hit a static wall at step {step}")
            break

    return {
        'config': config, 'true_env': true_env, 'trajectory': np.array(trajectory),
        'history': history, 'success': success, 'waypoints': waypoints,
        'replan_count': sum(history['replans']),
        'avg_mpc_solve_time': np.mean(mpc_solve_times) if mpc_solve_times else 0.0
    }