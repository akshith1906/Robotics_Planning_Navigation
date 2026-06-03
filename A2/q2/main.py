"""
DO NOT MODIFY THIS FILE.
"""
import argparse
import yaml
from pathlib import Path
from simulator import run_simulation
from utils import load_scenario
from visualize import render_results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=str, default='siren_song', help='Scene to run from q1/data/')
    args = parser.parse_args()

    project_root = Path(__file__).parent.resolve()
    
    with open(project_root / "config.yaml", "r") as f:
        config = yaml.safe_load(f)

    data_dir = project_root.parent / "q1" / "data"
    
    print(f"\n--- Running Hierarchical Navigation on: {args.scene} ---")
    
    true_env = load_scenario(args.scene, str(data_dir))
    
    results = run_simulation(config, true_env)
    
    avg_solve = results['avg_mpc_solve_time']
    freq = 1.0 / avg_solve if avg_solve > 0 else 0
    status = "✅ Reached Goal" if results['success'] else "❌ Failed (Collision or Timeout)"
    
    print(f"\nSimulation Complete: {status}")
    print(f"Global Replans Triggered: {results['replan_count']}")
    print(f"Avg Local Planner Solve Time: {avg_solve*1000:.2f} ms ({freq:.2f} Hz)")
    
    if freq < 15.0 and results['success']:
        print("⚠️ WARNING: Local planner failed the 15Hz minimum frequency constraint!")
        
    print("Generating assets...")
    render_results(args.scene, results)

if __name__ == "__main__":
    main()