import numpy as np


class Kinematics:
    def __init__(self, config):
        self.l1 = config["robot"]["l1"]
        self.l2 = config["robot"]["l2"]

    def forward(self, theta1, theta2):
        x = self.l1 * np.cos(theta1) + self.l2 * np.cos(theta1 + theta2)
        y = self.l1 * np.sin(theta1) + self.l2 * np.sin(theta1 + theta2)
        return np.array([x, y])

    def inverse(self, x, y):
        """
        Returns up to two IK solutions for the target (x, y).

        FIX: Previously returned solutions without verifying that forward
        kinematics round-trips back to the target. Floating-point edge cases
        near the workspace boundary (|d| just under 1) can produce solutions
        where arccos introduces enough error that the arm doesn't actually
        reach the target. We now verify each solution with a forward pass and
        discard any that deviate beyond a small tolerance.
        """
        l1, l2 = self.l1, self.l2

        d = (x**2 + y**2 - l1**2 - l2**2) / (2 * l1 * l2)

        if abs(d) > 1:
            return []

        theta2_1 = np.arccos(np.clip(d, -1.0, 1.0))
        theta2_2 = -theta2_1

        def theta1(theta2):
            return np.arctan2(y, x) - np.arctan2(
                l2 * np.sin(theta2), l1 + l2 * np.cos(theta2)
            )

        candidates = [
            np.array([theta1(theta2_1), theta2_1]),
            np.array([theta1(theta2_2), theta2_2]),
        ]

        # FIX: Verify each solution actually reaches the target via forward kinematics.
        # arccos near ±1 can have enough floating-point error to produce bad solutions.
        tolerance = 1e-6
        solutions = []
        for sol in candidates:
            reached = self.forward(sol[0], sol[1])
            if np.linalg.norm(reached - np.array([x, y])) < tolerance:
                solutions.append(sol)

        return solutions
