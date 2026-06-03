import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def update_obstacles_vo(cfg, obstacles):
    updated_obs = []
    obs_safety_cc = getattr(cfg, "obs_safety_cc", 0.0)
    dt = getattr(cfg, "dt", 0.1)
    min_b, max_b = cfg.map_bounds

    for i, obs in enumerate(obstacles):
        px, py = obs["cx"], obs["cy"]
        speed = obs["speed"]
        angle = obs["angle"]

        # Current velocity vector
        v = np.array([speed * np.cos(angle), speed * np.sin(angle)])

        for j, other in enumerate(obstacles):
            if i == j:
                continue

            p_rel = np.array([other["cx"] - px, other["cy"] - py])
            d = np.linalg.norm(p_rel)
            if d < 1e-5:
                continue

            R = obs["radius"] + other["radius"] + obs_safety_cc

            # Overlap case: steer directly away, but preserve speed
            if d <= R:
                phi = np.arctan2(p_rel[1], p_rel[0])
                # Point heading away from the other obstacle
                angle = wrap(phi + np.pi)
                v = np.array([speed * np.cos(angle), speed * np.sin(angle)])
                continue

            # Cone half-angle
            theta = np.arcsin(np.clip(R / d, -1.0, 1.0))
            phi = np.arctan2(p_rel[1], p_rel[0])

            v_other = np.array(
                [
                    other["speed"] * np.cos(other["angle"]),
                    other["speed"] * np.sin(other["angle"]),
                ]
            )

            v_rel = v - v_other
            v_rel_mag = np.linalg.norm(v_rel)
            if v_rel_mag < 1e-5:
                # Nudge tangentially to break symmetry
                angle = wrap(phi + np.pi / 2)
                v = np.array([speed * np.cos(angle), speed * np.sin(angle)])
                continue

            alpha = np.arctan2(v_rel[1], v_rel[0])

            # Inside the cone -> rotate v_rel out
            if abs(wrap(alpha - phi)) < theta:
                eps = 0.05
                if wrap(alpha - phi) >= 0:
                    alpha_new = phi + theta + eps
                else:
                    alpha_new = phi - theta - eps

                v_rel_new = v_rel_mag * np.array([np.cos(alpha_new), np.sin(alpha_new)])
                v_new = v_rel_new + v_other

                # Re-normalize to preserve the obstacle's own speed
                v_mag = np.linalg.norm(v_new)
                if v_mag > 1e-5:
                    v = (v_new / v_mag) * speed
                    angle = np.arctan2(v[1], v[0])

        # Integrate
        px += v[0] * dt
        py += v[1] * dt

        # Wall bounce
        if px < min_b:
            px = min_b
            angle = wrap(np.pi - angle)
        elif px > max_b:
            px = max_b
            angle = wrap(np.pi - angle)
        if py < min_b:
            py = min_b
            angle = -angle
        elif py > max_b:
            py = max_b
            angle = -angle

        updated_obs.append(
            {
                **obs,
                "cx": px,
                "cy": py,
                "speed": speed,
                "angle": angle,
            }
        )

    return updated_obs
