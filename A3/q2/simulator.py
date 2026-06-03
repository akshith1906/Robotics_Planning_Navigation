"""
DO NOT MODIFY.
"""

from src.collision_cone import update_obstacles_vo
from tqdm import tqdm
from utils import load_obstacles


class _Cfg:
    def __init__(self, d: dict):
        for k, v in d.items():
            setattr(self, k, v)
        if hasattr(self, "map_bounds"):
            self.map_bounds = tuple(self.map_bounds)


def run_simulation(config: dict, data_dir: str) -> dict:
    cfg = _Cfg(config)
    obstacles = load_obstacles(data_dir)

    history = [list(obstacles)]

    for _ in tqdm(range(cfg.max_steps), desc="Running Simulation"):
        obstacles = update_obstacles_vo(cfg=cfg, obstacles=obstacles)
        history.append(list(obstacles))

    return {
        "config": config,
        "obstacles_history": history,
    }
