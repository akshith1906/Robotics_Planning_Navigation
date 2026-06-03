"""
DO NOT MODIFY.
"""

import argparse
from pathlib import Path

import yaml
from simulator import run_simulation
from utils import load_obstacles
from visualize import plot_results, render


def main():
    project_root = Path(__file__).parent

    parser = argparse.ArgumentParser(description="NMPC Unicycle")
    parser.add_argument(
        "--scene",
        type=str,
        choices=["static", "dynamic"],
        default="static",
        help="Scene Configuration",
    )
    parser.add_argument(
        "--geometry",
        type=str,
        choices=["single_circle", "multi_circle"],
        default="single_circle",
        help="Obstacle Geometry Approximation",
    )
    args = parser.parse_args()

    config_path = project_root / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if args.scene:
        config["scene"] = args.scene
    if args.geometry:
        config["obs_geometry"] = args.geometry

    data_dir = project_root / "data"
    obstacles = load_obstacles(scene=config["scene"], data_dir=str(data_dir))

    results = run_simulation(config=config, obstacles=obstacles)

    avg_time_s = results["avg_solve_time"]
    avg_freq_hz = 1.0 / avg_time_s if avg_time_s > 0 else 0

    print(f"\nAverage solve time: {avg_time_s * 1000:.2f} ms ({avg_freq_hz:.2f} Hz)")

    results_dir = project_root.parent / "assets" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    output_config = config.get("output", {})

    anim_path = None
    if output_config.get("save_animation", False):
        anim_filename = output_config.get("animation_path", "q2.gif")
        anim_path = str(results_dir / anim_filename)

    if output_config.get("save_animation", False) or config["visualization"].get(
        "show_live", True
    ):
        render(results, save_path=anim_path)

    if output_config.get("save_plot", False):
        plot_filename = output_config.get("plot_path", "q2_plot.png")
        plot_path = str(results_dir / plot_filename)
        plot_results(results, save_path=plot_path)


if __name__ == "__main__":
    main()
