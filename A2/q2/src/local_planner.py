import numpy as np
import casadi as ca


class LocalPlanner:
    def __init__(self, config):
        self.config = config
        self.N  = config['mpc']['horizon']
        self.dt = config['mpc_fixed']['dt']

        self.R_robot       = config['robot']['radius']
        self.v_max         = config['control']['v_max']
        self.v_min         = config['control']['v_min']
        self.omega_max     = config['control']['omega_max']
        self.safety_margin = config['control']['safety_margin']
        self.max_obs       = config['mpc']['max_obstacles']

        self.slack_penalty = config.get('mpc', {}).get('slack_penalty', 1e4)

        self._build_solver()


    def _build_solver(self):
        self.opti = ca.Opti()

        # 1. Decision Variables
        self.X = self.opti.variable(3, self.N + 1)
        self.U = self.opti.variable(2, self.N)
        self.S = self.opti.variable(self.max_obs, self.N) 

        # 2. Parameters
        self.X0         = self.opti.parameter(3)
        self.X_ref      = self.opti.parameter(3, self.N + 1)
        self.Obs_params = self.opti.parameter(self.max_obs, 3) 
        self.num_obs    = self.opti.parameter(1)

        # 3. Cost Function
        w  = self.config['weights']
        gp = w['goal_position']
        gh = w['goal_heading']
        cu = w['control']
        sm = w['smoothness']

        Q      = np.diag([gp,       gp,       gh])
        Q_term = np.diag([gp * 2.5, gp * 2.5, gh * 4.0])

        R      = np.diag([cu * 0.05, cu * 0.5])

        R_delta = np.diag([0.0, sm * 10])

        v_reward = w.get('velocity_reward', 15.0)

        cost = 0
        for k in range(self.N):
            state_err = self.X[:, k] - self.X_ref[:, k]
            cost += ca.mtimes([state_err.T, Q, state_err])
            cost += ca.mtimes([self.U[:, k].T, R, self.U[:, k]])

            cost -= v_reward * self.U[0, k]

            if k > 0:
                delta_U = self.U[:, k] - self.U[:, k - 1]
                cost += ca.mtimes([delta_U.T, R_delta, delta_U])

        term_err = self.X[:, self.N] - self.X_ref[:, self.N]
        cost += ca.mtimes([term_err.T, Q_term, term_err])

        cost += self.slack_penalty * ca.sum1(ca.sum2(self.S))

        self.opti.minimize(cost)

        # 4. Hard Constraint — Initial Condition
        self.opti.subject_to(self.X[:, 0] == self.X0)

        # 5. Hard Constraints — Kinematic (Multiple Shooting, Forward Euler)
        for k in range(self.N):
            x_next     = self.X[0, k] + self.U[0, k] * ca.cos(self.X[2, k]) * self.dt
            y_next     = self.X[1, k] + self.U[0, k] * ca.sin(self.X[2, k]) * self.dt
            theta_next = self.X[2, k] + self.U[1, k] * self.dt

            self.opti.subject_to(self.X[0, k + 1] == x_next)
            self.opti.subject_to(self.X[1, k + 1] == y_next)
            self.opti.subject_to(self.X[2, k + 1] == theta_next)

        # 6. Hard Constraints — Actuation Bounds
        self.opti.subject_to(self.opti.bounded(self.v_min,      self.U[0, :], self.v_max))
        self.opti.subject_to(self.opti.bounded(-self.omega_max, self.U[1, :], self.omega_max))

        # 7. Hard Constraint — Slack Non-negativity
        self.opti.subject_to(self.opti.bounded(0, self.S, np.inf))

        # 8. Soft Constraints — Obstacle Avoidance via Slack Variables
        for i in range(self.max_obs):
            obs_x = self.Obs_params[i, 0]
            obs_y = self.Obs_params[i, 1]
            obs_r = self.Obs_params[i, 2]

            safe_dist_sq = (self.R_robot + obs_r + self.safety_margin) ** 2

            for k in range(1, self.N + 1):
                dist_sq = (self.X[0, k] - obs_x) ** 2 + (self.X[1, k] - obs_y) ** 2
                self.opti.subject_to(dist_sq + self.S[i, k - 1] >= safe_dist_sq)

        p_opts = {
            "expand": True,       
            "print_time": False,
        }
        s_opts = {
            "max_iter": 30,             
            "print_level": 0,
            "tol": 1e-1,
            "dual_inf_tol": 1.0,          
            "constr_viol_tol": 5e-2,      
            "compl_inf_tol": 1e-1,        
            "acceptable_tol": 1.0,        
            "acceptable_dual_inf_tol": 10.0,
            "acceptable_constr_viol_tol": 1e-1,
            "acceptable_compl_inf_tol": 1.0,
            "acceptable_obj_change_tol": 1e4,  
            "acceptable_iter": 2,
            "mu_strategy": "adaptive",
            "nlp_scaling_method": "gradient-based",
            "warm_start_init_point": "no",
            "linear_solver": "mumps",
            "mu_init": 1e-3,
            "max_soc": 2,
        }
        self.opti.solver("ipopt", p_opts, s_opts)

    _MAX_CIRCLES_PER_RECT = 3

    def _convert_obstacles_to_circles(self, obstacles):
        obs_circles = []

        for circ in obstacles.get('circles', []):
            obs_circles.append([circ['x'], circ['y'], circ['r']])

        for rect in obstacles.get('rectangles', []):
            if isinstance(rect, dict):
                cx    = rect['cx']
                cy    = rect['cy']
                w     = rect['w']
                h     = rect['h']
                angle = rect.get('angle', 0.0)
            else:
                x_min, y_min, x_max, y_max = rect[:4]
                w     = x_max - x_min
                h     = y_max - y_min
                cx    = x_min + w / 2.0
                cy    = y_min + h / 2.0
                angle = 0.0

            if w < 1e-3 or h < 1e-3:
                r_fallback = max(w, h) / 2.0 if max(w, h) > 1e-3 else self.safety_margin
                obs_circles.append([cx, cy, r_fallback])
                continue

            cos_a = np.cos(angle)
            sin_a = np.sin(angle)

            if w >= h:
                r_approx = h / 2.0
                n_ideal  = max(int(np.ceil(w / (2.0 * r_approx))), 1)
                n_circ   = min(n_ideal, self._MAX_CIRCLES_PER_RECT)
                if n_circ < n_ideal:
                    r_approx = (w / (2.0 * n_circ))
                local_xs = np.linspace(-w / 2.0 + r_approx, w / 2.0 - r_approx, n_circ)
                for lx in local_xs:
                    obs_circles.append([cx + lx * cos_a, cy + lx * sin_a, r_approx])
            else:
                r_approx = w / 2.0
                n_ideal  = max(int(np.ceil(h / (2.0 * r_approx))), 1)
                n_circ   = min(n_ideal, self._MAX_CIRCLES_PER_RECT)
                if n_circ < n_ideal:
                    r_approx = (h / (2.0 * n_circ))
                local_ys = np.linspace(-h / 2.0 + r_approx, h / 2.0 - r_approx, n_circ)
                for ly in local_ys:
                    obs_circles.append([cx + (-ly * sin_a), cy + (ly * cos_a), r_approx])

        return obs_circles

    def _convert_obstacles_to_circles_vis(self, obstacles):
        raw = self._convert_obstacles_to_circles(obstacles)
        return [{'c': [c[0], c[1]], 'r': c[2]} for c in raw]
        
    def clear_warm_start(self):
        if hasattr(self, 'last_X'):
            del self.last_X
            del self.last_U

    def solve(self, state, reference, obstacles):
        self.opti.set_value(self.X0, state)

        if reference.shape[0] < self.N + 1:
            padded_ref = np.tile(reference[-1, :], (self.N + 1, 1))
            padded_ref[:reference.shape[0], :] = reference
            self.opti.set_value(self.X_ref, padded_ref.T)
        else:
            self.opti.set_value(self.X_ref, reference[:self.N + 1, :].T)

        circ_obs = self._convert_obstacles_to_circles(obstacles)

        unique_circles = []
        for c in circ_obs:
            if not any(
                abs(c[0] - u[0]) < 0.05 and abs(c[1] - u[1]) < 0.05
                for u in unique_circles
            ):
                unique_circles.append(c)

        robot_xy = np.array(state[:2])
        unique_circles.sort(
            key=lambda c: (c[0] - robot_xy[0])**2 + (c[1] - robot_xy[1])**2
        )

        num_obs = min(len(unique_circles), self.max_obs)
        self.opti.set_value(self.num_obs, num_obs)

        obs_matrix = np.zeros((self.max_obs, 3))
        for i in range(num_obs):
            obs_matrix[i, :] = unique_circles[i]
        for i in range(num_obs, self.max_obs):
            obs_matrix[i, :] = [-100, -100, 0.0]

        self.opti.set_value(self.Obs_params, obs_matrix)

        if hasattr(self, 'last_X'):
            shifted_X = np.hstack((self.last_X[:, 1:], self.last_X[:, -1:]))
            shifted_U = np.hstack((self.last_U[:, 1:], self.last_U[:, -1:]))
            
            self.opti.set_initial(self.X, shifted_X)
            self.opti.set_initial(self.U, shifted_U)
            self.opti.set_initial(self.S, self.last_S)
        else:
            ref_init = (reference[:self.N + 1, :].T
                        if reference.shape[0] >= self.N + 1
                        else np.tile(state, (self.N + 1, 1)).T)
            self.opti.set_initial(self.X, ref_init)
            self.opti.set_initial(self.U, np.zeros((2, self.N)))
            self.opti.set_initial(self.S, np.zeros((self.max_obs, self.N)))

        try:
            sol        = self.opti.solve()
            u_opt      = sol.value(self.U)[:, 0]
            x_pred     = sol.value(self.X).T
            slack_vals = sol.value(self.S)

            self.last_X = sol.value(self.X)
            self.last_U = sol.value(self.U)
            
            S_val = sol.value(self.S)
            self.last_S = np.hstack((S_val[:, 1:], np.zeros((self.max_obs, 1))))

        except RuntimeError:
            try:
                u_opt      = self.opti.debug.value(self.U)[:, 0]
                x_pred     = self.opti.debug.value(self.X).T
                slack_vals = self.opti.debug.value(self.S)
            except Exception:
                u_opt      = np.array([0.0, 0.0])
                x_pred     = np.tile(state, (self.N + 1, 1))
                slack_vals = np.zeros((self.max_obs, self.N))

        return u_opt, x_pred, slack_vals
