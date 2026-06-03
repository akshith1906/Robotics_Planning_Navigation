import numpy as np

class UnicycleKinematics:
    def __init__(self, dt: float):
        self.dt = dt
        self._build()

    def _build(self):
        self.nx = 3  
        self.nu = 2 

    def __call__(self, state, control):
        x, y, theta = state
        v, omega = control
        
        x_next = x + v * np.cos(theta) * self.dt
        y_next = y + v * np.sin(theta) * self.dt
        theta_next = theta + omega * self.dt
        
        theta_next = (theta_next + np.pi) % (2 * np.pi) - np.pi
        
        return np.array([x_next, y_next, theta_next])

    def rollout(self, x0, controls):
        N = controls.shape
        trajectory = np.zeros((N + 1, self.nx))
        trajectory[0, :] = x0
        
        current_state = x0
        for i in range(N):
            current_state = self.__call__(current_state, controls[i, :])
            trajectory[i + 1, :] = current_state
            
        return trajectory
