import casadi as ca
import numpy as np

class UnicycleKinematics:
    def __init__(self, dt: float):
        self.dt = dt
        self._build()

    def _build(self):
        # 1. Define symbolic variables for state [x, y, theta]
        x_sym = ca.SX.sym('x')
        y_sym = ca.SX.sym('y')
        theta_sym = ca.SX.sym('theta')
        x = ca.vertcat(x_sym, y_sym, theta_sym)

        # 2. Define symbolic variables for control [v, omega]
        v_sym = ca.SX.sym('v')
        omega_sym = ca.SX.sym('omega')
        u = ca.vertcat(v_sym, omega_sym)

        # 3. Euler integration: x_{k+1} = x_k + f(x_k, u_k) * dt
        x_next = x + ca.vertcat(
            v_sym * ca.cos(theta_sym),
            v_sym * ca.sin(theta_sym),
            omega_sym
        ) * self.dt

        # Create the CasADi function
        self._f = ca.Function("f", [x, u], [x_next])

    def __call__(self, state, control):
        result = self._f(state, control)
        if isinstance(state, np.ndarray):
            return np.array(result).flatten()
        return result

    def rollout(self, x0, controls):
        controls = np.atleast_2d(controls)
        # Ensure controls are (N, 2)
        if controls.shape[0] == 2 and controls.shape[1] > 2:
             controls = controls.T
        elif controls.shape[1] != 2:
             controls = controls.reshape(-1, 2)

        N = controls.shape[0]
        trajectory = np.zeros((N + 1, 3))
        trajectory[0] = x0

        for k in range(N):
            trajectory[k + 1] = self(trajectory[k], controls[k])

        return trajectory
