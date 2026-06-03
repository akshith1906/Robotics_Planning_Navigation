import numpy as np
import torch


def euler_step(cfg, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Unicycle Euler integration

    Args:
        state:  current state [..., X]
        action: decision variable [..., 2]

    Returns:
        next_state: [..., X]
    """
    # FIX: Clamp action inputs BEFORE using them in the derivative,
    # not the resulting state after integration.
    a     = torch.clamp(action[..., 0], *cfg.a_bounds)
    alpha = torch.clamp(action[..., 1], *cfg.alpha_bounds)

    deriv = torch.zeros_like(state)
    deriv[..., 0] = state[..., 3] * torch.cos(state[..., 2])
    deriv[..., 1] = state[..., 3] * torch.sin(state[..., 2])
    deriv[..., 2] = state[..., 4]
    deriv[..., 3] = a
    deriv[..., 4] = alpha

    next_state = state + deriv * cfg.dt

    # Still clamp velocity and omega after integration to enforce hard limits
    next_state[..., 3] = torch.clamp(next_state[..., 3], *cfg.v_bounds)
    next_state[..., 4] = torch.clamp(next_state[..., 4], *cfg.omega_bounds)

    return next_state


def _wrap_angle(a: torch.Tensor) -> torch.Tensor:
    """Wrap angle to [-pi, pi]."""
    return (a + torch.pi) % (2 * torch.pi) - torch.pi


def mppi_step(
    cfg,
    state: torch.Tensor,
    U_nom: torch.Tensor,
    goal: np.ndarray,
    obs_pos: torch.Tensor,
    obs_rad: torch.Tensor,
) -> tuple:
    """
    Args:
        state:   current state [X]
        U_nom:   nominal control sequence [N, 2]
        goal:    goal dict with key "pos" -> [x, y]
        obs_pos: [N, #Obs, 2] obstacle future positions
        obs_rad: [#Obs] obstacle radii

    Returns:
        U_new:      [N, 2] updated nominal control sequence
        rollouts:   [K, N, 2] all sampled control sequences
        all_states: [K, N+1, X] states of all K rollouts
        cost:       [K] evaluated cost for each sampled sequence
    """
    device = state.device

    # ---- Sample noise perturbations [K, N, 2] ---------------------------
    noise = torch.randn(cfg.K, cfg.N, 2, device=device) * torch.tensor(
        cfg.sigma, device=device, dtype=state.dtype
    )

    rollouts = U_nom.unsqueeze(0) + noise
    rollouts[..., 0].clamp_(*cfg.a_bounds)
    rollouts[..., 1].clamp_(*cfg.alpha_bounds)

    # ---- Rollout all K sequences ----------------------------------------
    cost = torch.zeros(cfg.K, device=device, dtype=state.dtype)
    cur  = state.unsqueeze(0).expand(cfg.K, -1).clone()

    all_states = torch.zeros(cfg.K, cfg.N + 1, state.shape[-1], device=device, dtype=state.dtype)
    all_states[:, 0] = cur

    goal_pos = torch.tensor(goal["pos"], device=device, dtype=state.dtype)

    # Cost weights — use getattr so cfg can override any of them
    w_goal   = getattr(cfg, "w_goal",   1.0)
    w_head   = getattr(cfg, "w_head",   0.5)
    w_speed  = getattr(cfg, "w_speed",  0.3)
    w_obs    = getattr(cfg, "w_obs",    100.0)
    w_wall   = getattr(cfg, "w_wall",   1000.0)
    r_robot  = getattr(cfg, "robot_radius", 0.3)
    s_margin = getattr(cfg, "safety_margin", 0.4)

    for t in range(cfg.N):
        cur = euler_step(cfg, cur, rollouts[:, t])
        all_states[:, t + 1] = cur

        xy    = cur[:, :2]          # [K, 2]
        theta = cur[:, 2]           # [K]
        v     = cur[:, 3]           # [K]

        # -- Goal distance cost --
        cost += w_goal * torch.norm(xy - goal_pos, dim=-1)

        # -- Heading cost: penalise angle error toward goal ---------------
        ang_to_goal = torch.atan2(goal_pos[1] - xy[:, 1], goal_pos[0] - xy[:, 0])
        head_err    = torch.abs(_wrap_angle(theta - ang_to_goal))
        cost += w_head * head_err

        # -- Speed reward: encourage forward motion -----------------------
        cost -= w_speed * v.clamp(min=0)

        # -- Obstacle cost ------------------------------------------------
        obs_xy = obs_pos[t]                                  # [n_obs, 2]
        # FIX: compute distances explicitly to avoid cdist squeeze ambiguity
        diff   = xy.unsqueeze(1) - obs_xy.unsqueeze(0)      # [K, n_obs, 2]
        dists  = torch.norm(diff, dim=-1)                    # [K, n_obs]
        clearance  = dists - obs_rad.unsqueeze(0) - r_robot  # [K, n_obs]
        penetration = (s_margin - clearance).clamp(min=0)
        cost += w_obs * penetration.sum(dim=-1)

        # -- Wall cost ----------------------------------------------------
        lo, hi = cfg.map_bounds[0], cfg.map_bounds[1]
        wall_pen = (
            (lo - xy[:, 0]).clamp(min=0)
            + (xy[:, 0] - hi).clamp(min=0)
            + (lo - xy[:, 1]).clamp(min=0)
            + (xy[:, 1] - hi).clamp(min=0)
        )
        cost += w_wall * wall_pen

    # ---- Terminal cost --------------------------------------------------
    w_terminal = getattr(cfg, "w_terminal", 10.0)
    cost += w_terminal * torch.norm(all_states[:, -1, :2] - goal_pos, dim=-1)

    # ---- MPPI weight update ---------------------------------------------
    weights = torch.softmax(-(cost - cost.min()) / cfg.temperature, dim=0)
    U_new   = U_nom + torch.sum(weights[:, None, None] * noise, dim=0)

    # Momentum smoothing
    momentum = getattr(cfg, "momentum", 0.0)
    U_new = (1.0 - momentum) * U_new + momentum * U_nom

    U_new[..., 0].clamp_(*cfg.a_bounds)
    U_new[..., 1].clamp_(*cfg.alpha_bounds)

    return U_new, rollouts, all_states, cost
