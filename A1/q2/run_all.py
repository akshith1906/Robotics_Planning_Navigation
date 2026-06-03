"""
Run all four Q2 combinations automatically.
Place this file in the q2/ directory (same level as main.py) and run:
    python3 run_all.py
"""

import subprocess
import sys
import yaml
from pathlib import Path


COMBINATIONS = [
    ("static",  "single_circle"),
    ("dynamic", "single_circle"),
    ("static",  "multi_circle"),
    ("dynamic", "multi_circle"),
]

OUTPUT_NAMES = {
    ("static",  "single_circle"): ("q2-single-static.gif",  "q2_plot-single-static.png"),
    ("dynamic", "single_circle"): ("q2-single-dynamic.gif", "q2_plot-single-dynamic.png"),
    ("static",  "multi_circle"):  ("q2-multi-static.gif",   "q2_plot-multi-static.png"),
    ("dynamic", "multi_circle"):  ("q2-multi-dynamic.gif",  "q2_plot-multi-dynamic.png"),
}

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def patch_config(scene: str, geometry: str):
    """Temporarily patch animation_path and plot_path in config.yaml."""
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

    anim_name, plot_name = OUTPUT_NAMES[(scene, geometry)]
    config["output"]["animation_path"] = anim_name
    config["output"]["plot_path"]       = plot_name
    config["scene"]       = scene
    config["obs_geometry"] = geometry

    with open(CONFIG_PATH, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def main():
    separator = "=" * 50

    for i, (scene, geometry) in enumerate(COMBINATIONS, 1):
        print(f"\n{separator}")
        print(f" [{i}/4]  scene={scene}  geometry={geometry}")
        print(separator)

        patch_config(scene, geometry)

        result = subprocess.run(
            [sys.executable, "main.py", "--scene", scene, "--geometry", geometry],
            cwd=Path(__file__).parent / "src",
        )

        if result.returncode != 0:
            print(f"  ERROR: combination {scene}/{geometry} failed.")
        else:
            anim, plot = OUTPUT_NAMES[(scene, geometry)]
            print(f"  Saved: {anim}, {plot}")

    print(f"\n{separator}")
    print(" All four combinations complete.")
    print(f" Results in: q2/../assets/results/")
    print(separator)


if __name__ == "__main__":
    main()
