import numpy as np
from utils import check_arm_collision


class CollisionChecker:
    def __init__(self, config):
        self.l1 = config["robot"]["l1"]
        self.l2 = config["robot"]["l2"]

    # ------------------------------------------------------------------
    # 2-D geometry primitives
    # ------------------------------------------------------------------

    @staticmethod
    def _cross(o, a, b):
        """Signed 2-D cross product of (a-o) × (b-o)."""
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    @staticmethod
    def _on_segment(p, q, r):
        """
        Return True if point r lies on segment p-q.
        Assumes r is already known to be collinear with p and q.
        """
        return (min(p[0], q[0]) - 1e-9 <= r[0] <= max(p[0], q[0]) + 1e-9 and
                min(p[1], q[1]) - 1e-9 <= r[1] <= max(p[1], q[1]) + 1e-9)

    def _segments_intersect(self, p1, p2, p3, p4):
        """
        Return True if segment p1-p2 properly or improperly intersects p3-p4.

        Uses signed cross products (orientation test) plus on-segment checks
        for collinear / grazing cases.  An epsilon guard prevents floating-point
        mis-classification at coincident lines.
        """
        EPS = 1e-9
        d1 = self._cross(p3, p4, p1)
        d2 = self._cross(p3, p4, p2)
        d3 = self._cross(p1, p2, p3)
        d4 = self._cross(p1, p2, p4)

        # Proper intersection: endpoints straddle the opposing segment
        if (((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS)) and
                ((d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS))):
            return True

        # Collinear / touching cases
        if abs(d1) <= EPS and self._on_segment(p3, p4, p1): return True
        if abs(d2) <= EPS and self._on_segment(p3, p4, p2): return True
        if abs(d3) <= EPS and self._on_segment(p1, p2, p3): return True
        if abs(d4) <= EPS and self._on_segment(p1, p2, p4): return True

        return False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_safe(self, theta, obstacles):
        """
        Returns True if the arm configuration theta is collision-free.

        check_arm_collision already tests:
          - joint endpoints (origin, elbow, tip) via point_in_polygon
          - link segments (base→elbow, elbow→tip) via intersect against each
            polygon edge

        FIX: The original intersect checks in utils.py only tested against
        polygon edges up to index len(poly)-1, missing the closing edge from
        poly[-1] back to poly[0]. The loop `for i in range(len(poly) - 1)`
        produces edges (poly[0],poly[1]) ... (poly[n-2],poly[n-1]) but NOT
        (poly[n-1],poly[0]). We fix this in utils.py (see check_arm_collision).
        CollisionChecker itself is unchanged; the fix lives upstream.
        """
        return check_arm_collision(theta, self.l1, self.l2, obstacles) == -1
