import time
import casadi as ca
import numpy as np

from .kinematics import UnicycleKinematics


class UnicycleMPC:
    def __init__(self, config: dict):
        """
        Initialize MPC controller.

        Args:
            config: Configuration dict containing:
                - mpc.horizon:        Prediction horizon N
                - mpc.dt:             Time step [s]
                - mpc.max_obstacles:  K nearest rectangles considered
                - robot.radius:       Robot radius [m]
                - control.v_min, v_max, omega_max: Control bounds
                - weights.goal_position, goal_heading, control, smoothness, collision
                - collision_method:   "slack" or "penalty"
                - obs_geometry:       "single_circle" or "multi_circle"
                - multi_circle.n_circles: circles per obstacle rectangle
        """
        self.config = config
        self.dt     = config["mpc"]["dt"]
        self.kinematics = UnicycleKinematics(dt=self.dt)

        self.horizon          = config["mpc"]["horizon"]
        self.collision_method = config.get("collision_method", "slack")
        self.last_applied_ctrl = np.zeros(2)

        # simulator.py expands each of the K nearest rectangles into n_circles
        # circles and passes ALL of them to mpc.solve(). The NLP parameter
        # vector must have a slot for every circle that arrives, otherwise
        # mpc.solve() silently truncates and ignores distant circles.
        #
        #   single_circle: K rects  -> K circles  -> obs_limit = K
        #   multi_circle:  K rects  -> K*n circles -> obs_limit = K * n_circles
        k          = config["mpc"]["max_obstacles"]
        mode       = config.get("obs_geometry", "single_circle")
        n_circles  = config.get("multi_circle", {}).get("n_circles", 1)
        self.obs_limit = k * n_circles if mode == "multi_circle" else k

        # One slack variable per (horizon step x obstacle circle)
        self.n_slacks = self.horizon * self.obs_limit

        # Warm-start cache: full solution vector from the previous solve
        self._prev_sol = None

        self._build_solver()

    # ---------------------------------------------------------------------- #
    def _build_solver(self):
        """
        Build the CasADi / IPOPT NLP.

        Decision-variable layout
        ________________________
          slack  : [U (2xN) | X (3x(N+1)) | S (NxK)]
          penalty: [U (2xN) | X (3x(N+1))           ]

        Parameter layout  (total = 3 + obs_limit*5 + 3 + 2)
        _____________________________________________________
          [goal(3) | obs_0...obs_{obs_limit-1}(obs_limit*5) | state(3) | u_prev(2)]
          Each obstacle block: [cx, cy, radius, v, angle]

        Collision on s_next (not s_now)
        ________________________________
          Collision is evaluated at states[:,step+1] with the obstacle
          predicted at (step+1)*dt. This ensures:
            - Every collision cost is a function of the current control
            - The gradient always points the robot away from obstacles
            - Being currently inside an obstacle does not produce a
              constant irreducible cost that traps the solver at v=0
        """
        N = self.horizon
        K = self.obs_limit

        # ── 1. Decision variables ──────────────────────────────────────────
        actions = ca.SX.sym("act", 2, N)
        states  = ca.SX.sym("st",  3, N + 1)

        if self.collision_method == "slack":
            slacks   = ca.SX.sym("s", N * K)
            dec_vars = ca.vertcat(ca.vec(actions), ca.vec(states), slacks)
        else:
            slacks   = None
            dec_vars = ca.vertcat(ca.vec(actions), ca.vec(states))

        # ── 2. Parameters ──────────────────────────────────────────────────
        total_p = 3 + K * 5 + 3 + 2
        prm     = ca.SX.sym("prm", total_p)

        target_pt = prm[0:3]
        obs_chunk = prm[3 : 3 + K * 5]
        curr_pt   = prm[3 + K * 5     : 3 + K * 5 + 3]
        prev_cmd  = prm[3 + K * 5 + 3 : ]

        # ── 3. Cost and constraints ────────────────────────────────────────
        cost_val = 0.0
        W        = self.config["weights"]
        r_bot    = self.config["robot"]["radius"]

        g_eq   = [states[:, 0] - curr_pt]
        g_ineq = []

        for step in range(N):
            s_now = states[:, step]
            u_now = actions[:, step]

            # Dynamics: x_{k+1} = f(x_k, u_k)
            g_eq.append(states[:, step + 1] - self.kinematics(s_now, u_now))

            # A. Position tracking
            xy_err = s_now[:2] - target_pt[:2]
            cost_val += W["goal_position"] * ca.dot(xy_err, xy_err)

            # B. Heading error (angle-wrapped)
            h_err     = s_now[2] - target_pt[2]
            h_wrapped = ca.atan2(ca.sin(h_err), ca.cos(h_err))
            cost_val += W["goal_heading"] * h_wrapped ** 2

            # C. Control effort
            cost_val += W["control"] * ca.dot(u_now, u_now)

            # D. Smoothness
            prior_u = actions[:, step - 1] if step > 0 else prev_cmd
            du = u_now - prior_u
            cost_val += W["smoothness"] * ca.dot(du, du)

            # E. Collision — on NEXT state so cost is always a function
            #    of the current control decision
            s_next   = states[:, step + 1]
            future_t = (step + 1) * self.dt

            for o_id in range(K):
                base    = o_id * 5
                cx      = obs_chunk[base]
                cy      = obs_chunk[base + 1]
                o_rad   = obs_chunk[base + 2]
                o_vel   = obs_chunk[base + 3]
                o_theta = obs_chunk[base + 4]

                pred_x = cx + o_vel * ca.cos(o_theta) * future_t
                pred_y = cy + o_vel * ca.sin(o_theta) * future_t

                dist_sq   = ca.sumsqr(s_next[:2] - ca.vertcat(pred_x, pred_y))
                thresh_sq = (r_bot + o_rad) ** 2

                if self.collision_method == "slack":
                    s_var = slacks[step * K + o_id]
                    # g = dist^2 - thresh^2 + s >= 0
                    g_ineq.append(dist_sq - thresh_sq + s_var)
                    cost_val += W["collision"] * s_var ** 2
                else:
                    violation = ca.fmax(0.0, thresh_sq - dist_sq)
                    cost_val += W["collision"] * violation ** 2

        # Terminal cost
        term_err  = states[:2, N] - target_pt[:2]
        cost_val += (W["goal_position"] * 10.0) * ca.dot(term_err, term_err)

        # ── 4. Assemble NLP ────────────────────────────────────────────────
        all_eq = ca.vertcat(*g_eq)

        if self.collision_method == "slack" and g_ineq:
            g_expr = ca.vertcat(all_eq, ca.vertcat(*g_ineq))
        else:
            g_expr = all_eq

        self._n_eq   = all_eq.shape[0]
        self._n_ineq = len(g_ineq) if self.collision_method == "slack" else 0

        nlp = {"x": dec_vars, "f": cost_val, "g": g_expr, "p": prm}

        opts = {
            "ipopt.print_level":           0,
            "print_time":                  False,
            "ipopt.print_user_options":    "no",
            "ipopt.tol":                   1e-3,
            "ipopt.acceptable_tol":        1e-2,
            "ipopt.warm_start_init_point": "yes",
            "ipopt.max_iter":              150,
        }
        self.solver = ca.nlpsol("mpc", "ipopt", nlp, opts)

        self._n_dec = 2 * N + 3 * (N + 1)
        if self.collision_method == "slack":
            self._n_dec += self.n_slacks

    # ---------------------------------------------------------------------- #
    def _make_initial_guess(self, state, goal):
        """
        Warm-start initial guess.
          1. Shift previous solution forward — avoids v=0 local minimum.
          2. First call: straight-line drive toward goal.
        """
        N   = self.horizon
        n_u = 2 * N
        n_x = 3 * (N + 1)

        if self._prev_sol is not None:
            prev_U    = self._prev_sol[:n_u].reshape((N, 2))
            shifted_U = np.vstack([prev_U[1:], prev_U[-1:]])
            traj      = self.kinematics.rollout(state, shifted_U)

            x0 = np.zeros(self._n_dec)
            x0[:n_u]           = shifted_U.flatten()
            x0[n_u : n_u + n_x] = traj.flatten()
            return x0

        v_nom     = self.config["control"]["v_max"] * 0.5
        dx, dy    = goal[0] - state[0], goal[1] - state[1]
        heading   = np.arctan2(dy, dx)
        dtheta    = (heading - state[2] + np.pi) % (2 * np.pi) - np.pi
        omega_nom = np.clip(dtheta / (self.horizon * self.dt),
                            -self.config["control"]["omega_max"],
                             self.config["control"]["omega_max"])

        init_U = np.tile([v_nom, omega_nom], (self.horizon, 1))
        traj   = self.kinematics.rollout(state, init_U)

        x0 = np.zeros(self._n_dec)
        x0[:n_u]           = init_U.flatten()
        x0[n_u : n_u + n_x] = traj.flatten()
        return x0

    # ---------------------------------------------------------------------- #
    def solve(self, state, goal, obstacles: list):
        """
        Solve the MPC optimisation for one control step.

        Args:
            state:     Current robot state  [x, y, theta]
            goal:      Goal state           [x, y, theta]
            obstacles: List of circle dicts with keys: cx, cy, radius, v, angle.
                       Generated by simulator.py: K rectangles x n_circles each.
                       Length = obs_limit (= K for single_circle, K*n for multi).

        Returns:
            X_opt:      State trajectory  (3, N+1)
            U_opt:      Control sequence  (2, N)
            solve_time: Solver wall-clock time [s]
        """
        N = self.horizon
        K = self.obs_limit

        # ── 1. Parameter vector ────────────────────────────────────────────
        p = np.zeros(3 + K * 5 + 3 + 2)
        p[0:3] = goal

        ptr = 3
        for obs in obstacles[:K]:
            p[ptr : ptr + 5] = [
                obs["cx"], obs["cy"], obs["radius"], obs["v"], obs["angle"]
            ]
            ptr += 5

        p[3 + K * 5 : 3 + K * 5 + 3] = state
        p[3 + K * 5 + 3 :]            = self.last_applied_ctrl

        # ── 2. Decision-variable bounds ────────────────────────────────────
        v_min = self.config["control"]["v_min"]
        v_max = self.config["control"]["v_max"]
        w_lim = self.config["control"]["omega_max"]

        u_lb = [v_min, -w_lim] * N
        u_ub = [v_max,  w_lim] * N
        x_lb = [-np.inf] * (3 * (N + 1))
        x_ub = [ np.inf] * (3 * (N + 1))

        if self.collision_method == "slack":
            s_lb = [0.0]    * self.n_slacks
            s_ub = [np.inf] * self.n_slacks
            lbx  = np.array(u_lb + x_lb + s_lb)
            ubx  = np.array(u_ub + x_ub + s_ub)
        else:
            lbx = np.array(u_lb + x_lb)
            ubx = np.array(u_ub + x_ub)

        # ── 3. Constraint bounds ───────────────────────────────────────────
        lbg = np.zeros(self._n_eq + self._n_ineq)
        ubg = np.concatenate([
            np.zeros(self._n_eq),
            np.full(self._n_ineq, np.inf),
        ])

        # ── 4. Warm-started initial guess ──────────────────────────────────
        x0_guess = self._make_initial_guess(state, goal)

        # ── 5. Solve ───────────────────────────────────────────────────────
        t0  = time.time()
        sol = self.solver(
            x0  = x0_guess,
            p   = p,
            lbx = lbx,
            ubx = ubx,
            lbg = lbg,
            ubg = ubg,
        )
        solve_time = time.time() - t0

        # ── 6. Extract solution ────────────────────────────────────────────
        sol_flat       = sol["x"].full().flatten()
        self._prev_sol = sol_flat.copy()

        n_u   = 2 * N
        U_opt = sol_flat[:n_u].reshape((N, 2)).T   # (2, N)

        self.last_applied_ctrl[:] = U_opt[:, 0]

        X_opt = self.kinematics.rollout(state, controls=U_opt.T).T  # (3, N+1)

        return X_opt, U_opt, solve_time
