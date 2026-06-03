import numpy as np
import torch
from .mppi import euler_step, mppi_step


def calc_obstacle_trajectory(cfg, obstacles: list, device: torch.device):
    """Extrapolate obstacles over the MPPI horizon using constant-velocity
    with wall-bounce simulation.

    Args:
        obstacles: List of obstacle dicts (cx, cy, radius, angle, speed)

    Returns:
        pos: [N, n_obs, 2] float tensor of future positions
        rad: [n_obs]       float tensor of radii
    """
    # FIX: bounce is a sequential operation — velocity flips when a wall is
    # hit, so we must step through time rather than using a closed-form
    # vectorised formula (which only works for at most one bounce).
    lo, hi = cfg.map_bounds[0], cfg.map_bounds[1]

    # Work in plain tensors on device for speed
    cx  = torch.tensor([o["cx"]     for o in obstacles], device=device, dtype=torch.float32)
    cy  = torch.tensor([o["cy"]     for o in obstacles], device=device, dtype=torch.float32)
    rad = torch.tensor([o["radius"] for o in obstacles], device=device, dtype=torch.float32)
    ang = torch.tensor([o["angle"]  for o in obstacles], device=device, dtype=torch.float32)
    spd = torch.tensor([o["speed"]  for o in obstacles], device=device, dtype=torch.float32)

    vx = spd * torch.cos(ang)   # [n_obs]
    vy = spd * torch.sin(ang)   # [n_obs]

    pos_list = []
    for _ in range(cfg.N):
        cx = cx + vx * cfg.dt
        cy = cy + vy * cfg.dt

        # Reflect off x walls
        mask_xhi = cx > hi;  cx[mask_xhi] = hi;  vx[mask_xhi] *= -1
        mask_xlo = cx < lo;  cx[mask_xlo] = lo;  vx[mask_xlo] *= -1

        # Reflect off y walls
        mask_yhi = cy > hi;  cy[mask_yhi] = hi;  vy[mask_yhi] *= -1
        mask_ylo = cy < lo;  cy[mask_ylo] = lo;  vy[mask_ylo] *= -1

        pos_list.append(torch.stack([cx, cy], dim=-1))   # [n_obs, 2]

    pos = torch.stack(pos_list, dim=0)   # [N, n_obs, 2]
    return pos, rad


def execute_step(
    cfg,
    state: torch.Tensor,
    U_nom: torch.Tensor,
    goal: dict,
    obs_pos: torch.Tensor,
    obs_rad: torch.Tensor,
) -> tuple:
    """Run one full MPPI iteration and apply the first action.

    Returns:
        new_state:  [5]                 updated robot state
        new_U_nom:  [N, 2]              warm-started nominal sequence
        action:     [2]                 control that was applied
        opt_xy:     [N+1, 2]            planned xy trajectory
        candidates: [num_elites, N, 2]  xy positions of the elite rollouts
    """
    U_new, rollouts, all_states, costs = mppi_step(
        cfg, state, U_nom, goal, obs_pos, obs_rad
    )

    # Apply the first control action
    action    = U_new[0]
    new_state = euler_step(cfg, state, action)

    # Warm-start: shift sequence left, repeat last action for the new tail
    new_U_nom      = torch.zeros_like(U_new)
    new_U_nom[:-1] = U_new[1:]
    new_U_nom[-1]  = U_new[-1]

    # Build the planned trajectory by rolling out U_new from current state
    opt_states    = torch.zeros(cfg.N + 1, 5, device=state.device, dtype=state.dtype)
    opt_states[0] = state
    for t in range(cfg.N):
        opt_states[t + 1] = euler_step(cfg, opt_states[t], U_new[t])
    opt_xy = opt_states[:, :2].cpu().numpy()   # [N+1, 2]

    # Select elite rollouts by lowest cost
    # FIX: guard against cfg.num_elites being undefined
    num_elites = getattr(cfg, "num_elites", 10)
    elite_idx  = torch.argsort(costs)[:num_elites]
    candidates = all_states[elite_idx, :, :2].cpu().numpy()   # [num_elites, N+1, 2]

    return new_state, new_U_nom, action, opt_xy, candidates
