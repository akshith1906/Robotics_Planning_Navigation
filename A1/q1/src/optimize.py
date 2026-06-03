import casadi as ca
import numpy as np


def adam_step(params, grad, m, v, t, alpha, beta1, beta2, epsilon=1e-8):
    """
    Args:
        params: Current parameters
        grad: Gradient at current parameters
        m: First moment estimate
        v: Second moment estimate
        t: Current iteration number
        alpha: Learning rate
        beta1: Exponential decay rate for first moment
        beta2: Exponential decay rate for second moment
        epsilon: Small constant for numerical stability

    Returns:
        new_params: Updated parameters
        new_m: Updated first moment estimate
        new_v: Updated second moment estimate
    """

    new_m = beta1 * m + (1 - beta1) * grad
    new_v = beta2 * v + (1 - beta2) * (grad ** 2)
    m_hat = new_m / (1 - beta1 ** t)
    v_hat = new_v / (1 - beta2 ** t)
    new_params = params - alpha * m_hat / (np.sqrt(v_hat) + epsilon)

    return new_params, new_m, new_v


def optimize(adam_config, x0, objective):
    """
    Run ADAM Optimization
    """

    alpha = adam_config["alpha"]
    beta1 = adam_config["beta1"]
    beta2 = adam_config["beta2"]
    max_iter = adam_config["max_iter"]

    params = np.array(x0, dtype=float).flatten()
    m = np.zeros_like(params)
    v = np.zeros_like(params)

    # Create CasADi functions and run optimization for max_iter+1
    x_sym = objective["x_sym"]
    f_expr = objective["f_expr"]
    grad_expr = ca.gradient(f_expr, x_sym)
    
    grad_fn = ca.Function('grad', [x_sym], [grad_expr])
    cost_fn = ca.Function('cost', [x_sym], [f_expr])
    
    for t in range(1, max_iter + 1):
        grad_val = np.array(grad_fn(params)).flatten()
        params, m, v = adam_step(params, grad_val, m, v, t, alpha, beta1, beta2, 1e-8)
        
        if t % 200 == 0:
            cost = float(cost_fn(params))
            print(f"Iter {t}: Cost = {cost:.4f}")

    return params


def plan_motion(config):
    """
    Plan collision-free motion for a rod from start to goal.

    Returns:
        trajectory: 3 x (N+1) array of [x, y, theta] over time
    """
    adam_config = config["adam"]

    N = config["horizon"]
    start_pose = config["start_pose"]
    goal_pose = config["goal_pose"]
    obstacles = config["obstacles"]
    rod_length = config["rod"]["length"]
    rod_radius = config["rod"]["radius"]

    rod_half_length = rod_length / 2.0

    # rod_model = ...  # Think of the most straight-forward geometry to represent the rod. Perhaps solve Q2 first ;)

    n_vars = N - 1  # Start and Goal are fixed
    X_sym = ca.MX.sym("X", 3 * n_vars)

    X_inner = ca.reshape(X_sym, 3, n_vars).T
    X_full = ca.vertcat(ca.DM(start_pose).T, X_inner, ca.DM(goal_pose).T)

    total_cost = 0.0

    # 1. Smoothness Cost
    diffs = X_full[1:, :] - X_full[:-1, :]
    total_cost += config["weights"]["smoothness"] * ca.sumsqr(diffs)

    # 2. Collision Cost
    for k in range(1, N):
        x, y, th = X_full[k, 0], X_full[k, 1], X_full[k, 2]
        
        # Calculate rod endpoints
        dx = rod_half_length * ca.cos(th)
        dy = rod_half_length * ca.sin(th)
        p1 = ca.vertcat(x - dx, y - dy)
        p2 = ca.vertcat(x + dx, y + dy)
        
        rod_vec = p2 - p1
        rod_len_sq = ca.dot(rod_vec, rod_vec)

        for obs in obstacles:
            ox, oy, r_obs = obs
            center = ca.vertcat(ox, oy)
            
            # Project obstacle center onto rod segment
            t = ca.dot(center - p1, rod_vec) / rod_len_sq
            t_clamped = ca.fmax(0.0, ca.fmin(1.0, t))
            
            closest_pt = p1 + t_clamped * rod_vec
            dist_sq = ca.sumsqr(center - closest_pt)
            
            # Penalize if distance < (rod_radius + obs_radius + buffer)
            min_dist = rod_radius + r_obs + 0.05
            violation = ca.fmax(0.0, min_dist**2 - dist_sq)
            total_cost += config["weights"]["collision"] * (violation**2)

    initial_guess = np.zeros((n_vars, 3))  # You can assume as simple as a straight-line
    initial_guess[:, 0] = np.linspace(start_pose[0], goal_pose[0], N+1)[1:-1]
    initial_guess[:, 1] = np.linspace(start_pose[1], goal_pose[1], N+1)[1:-1]

    steps = np.linspace(0, np.pi, n_vars)
    initial_guess[:, 2] = np.pi/2 * np.sin(steps)

    objective = {"x_sym": X_sym, "f_expr": total_cost}
    params = optimize(adam_config, initial_guess.flatten(), objective)

    X_opt = params.reshape(n_vars, 3)
    trajectory = np.vstack([start_pose, X_opt, goal_pose]).T

    return trajectory
