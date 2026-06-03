"""
DO NOT MODIFY.
"""

from pathlib import Path

import yaml
from simulator import run_simulation
from visualize import render


def main():
    project_root = Path(__file__).parent

    config_path = project_root / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    data_dir = str(project_root / "data")
    results = run_simulation(config, data_dir)

    output_cfg = config.get("output", {})

    anim_path = None
    if output_cfg.get("save_animation", False):
        raw = output_cfg.get("animation_path", "../assets/q3/q3.gif")
        anim_path = str((project_root / raw).resolve())
        Path(anim_path).parent.mkdir(parents=True, exist_ok=True)

    render(results, save_path=anim_path)


if __name__ == "__main__":
    main()
