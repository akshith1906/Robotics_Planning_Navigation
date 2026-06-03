import math


class AgentGeometry:
    @staticmethod
    def rect_to_single_circle(width: float, height: float) -> float:
        # Bounding circle radius using Pythagorean theorem
        return math.hypot(width / 2.0, height / 2.0)

    @staticmethod
    def rect_to_multi_circles(
        cx: float, cy: float, width: float, height: float, angle: float, n_circles: int
    ) -> list:
        if n_circles == 1:
            radius = math.hypot(width / 2.0, height / 2.0)
            return [(cx, cy, radius)]

        # 1. Determine which side is the 'major' axis
        if width >= height:
            major_len = width
            minor_len = height
            active_angle = angle
        else:
            major_len = height
            minor_len = width
            # Rotate the direction of circle placement by 90 degrees
            active_angle = angle + (math.pi / 2.0)

        # 2. Calculate dimensions for the circles
        step = major_len / n_circles
        # Radius must cover half the step and half the minor axis (the 'thickness')
        radius = math.hypot(step / 2.0, minor_len / 2.0)

        circles = []
        # 3. Calculate the starting offset (center of the first circle)
        start_offset = -(major_len / 2.0) + (step / 2.0)

        for i in range(n_circles):
            # Offset from the center along the major axis
            offset = start_offset + (i * step)

            # 4. Project the offset using trigonometry
            circ_x = cx + offset * math.cos(active_angle)
            circ_y = cy + offset * math.sin(active_angle)

            circles.append((circ_x, circ_y, radius))

        return circles

    @staticmethod
    def get_obstacle_model(obstacle, mode: str, n_circles: int) -> list:
        cx = obstacle["cx"] if isinstance(obstacle, dict) else obstacle.cx
        cy = obstacle["cy"] if isinstance(obstacle, dict) else obstacle.cy
        w  = obstacle["width"]  if isinstance(obstacle, dict) else obstacle.width
        h  = obstacle["height"] if isinstance(obstacle, dict) else obstacle.height
        a  = obstacle["angle"]  if isinstance(obstacle, dict) else obstacle.angle

        if mode == "single_circle":
            return [(cx, cy, AgentGeometry.rect_to_single_circle(w, h))]
        return AgentGeometry.rect_to_multi_circles(cx, cy, w, h, a, n_circles)


def filter_nearest_obstacles(robot_pos, obstacles: list, max_count: int):
    """
    Return the max_count obstacle rectangles whose centers are nearest to the robot.
    Returns rectangle dicts/objects so that simulator.py can call
    get_obstacle_model() on them for geometry expansion.
    """
    if len(obstacles) <= max_count:
        return obstacles, set(range(len(obstacles)))

    rx, ry = robot_pos[0], robot_pos[1]

    dists = []
    for i, obs in enumerate(obstacles):
        cx = obs["cx"] if isinstance(obs, dict) else obs.cx
        cy = obs["cy"] if isinstance(obs, dict) else obs.cy
        sq_dist = (cx - rx) ** 2 + (cy - ry) ** 2
        dists.append((sq_dist, i, obs))

    dists.sort(key=lambda x: x[0])

    nearest    = [item[2] for item in dists[:max_count]]
    indices    = set(item[1] for item in dists[:max_count])

    return nearest, indices
