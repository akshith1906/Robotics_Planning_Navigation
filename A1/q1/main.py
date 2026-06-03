"""
DO NOT MODIFY THIS FILE.
"""

import yaml
from src.optimize import plan_motion
from visualize import render


def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    print("Planning motion...")
    trajectory = plan_motion(config)

    expected_shape = (3, config["horizon"] + 1)
    assert trajectory.shape == expected_shape, (
        f"Expected trajectory shape {expected_shape}, got {trajectory.shape}"
    )

    render(config, trajectory)


if __name__ == "__main__":
    main()
