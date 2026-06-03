import numpy as np

class PRM:
    def __init__(self, config):
        # Dynamically bump samples to ensure narrow mazes connect perfectly
        self.samples = max(config["prm"]["samples"], 2500)
        self.r_connect = config["prm"]["connection_radius"]
        self.r_robot = config["robot"]["radius"]
        self.mcr_weight = config["prm"]["mcr_penalty_weight"]
        self.rng = np.random.default_rng(42)
        
        self.walls = []
        self.rects = []
        self.circles = []

    def point_valid(self, p):
        px, py = p[0], p[1]
        
        # EXACT OBB MATCH for Hard Walls
        for w in self.walls:
            cx, cy, w_w, w_h, angle = w
            dx = px - cx
            dy = py - cy
            cos_a, sin_a = np.cos(-angle), np.sin(-angle)
            lx = dx * cos_a - dy * sin_a
            ly = dx * sin_a + dy * cos_a
            dist_x = max(0, abs(lx) - w_w / 2.0)
            dist_y = max(0, abs(ly) - w_h / 2.0)
            if np.sqrt(dist_x**2 + dist_y**2) < self.r_robot:
                return False
                
        # Soft obstacles are explicitly ignored here to allow MCR sampling
        return True

    def segment_hits(self, p1, p2):
        hits = set()
        p1, p2 = np.array(p1), np.array(p2)
        dist_seg = np.linalg.norm(p2 - p1)
        if dist_seg == 0: return hits
        
        # Match validator's discrete sampling density exactly
        num_samples = max(2, int(dist_seg / 0.05))
        pts = np.linspace(p1, p2, num_samples)
        pts_x = pts[:, 0]
        pts_y = pts[:, 1]

        # HARD WALL CHECK (Vectorized)
        for w in self.walls:
            cx, cy, w_w, w_h, angle = w
            dx = pts_x - cx
            dy = pts_y - cy
            cos_a, sin_a = np.cos(-angle), np.sin(-angle)
            lx = dx * cos_a - dy * sin_a
            ly = dx * sin_a + dy * cos_a
            dist_x = np.maximum(0, np.abs(lx) - w_w / 2.0)
            dist_y = np.maximum(0, np.abs(ly) - w_h / 2.0)
            dist_arr = np.sqrt(dist_x**2 + dist_y**2)
            if np.any(dist_arr < self.r_robot):
                return None  # Immediate Hard Collision

        # SOFT RECTANGLES (Vectorized)
        for i, r in enumerate(self.rects):
            cx, cy, w_w, w_h, angle = r['cx'], r['cy'], r['w'], r['h'], r['angle']
            dx = pts_x - cx
            dy = pts_y - cy
            cos_a, sin_a = np.cos(-angle), np.sin(-angle)
            lx = dx * cos_a - dy * sin_a
            ly = dx * sin_a + dy * cos_a
            dist_x = np.maximum(0, np.abs(lx) - w_w / 2.0)
            dist_y = np.maximum(0, np.abs(ly) - w_h / 2.0)
            dist_arr = np.sqrt(dist_x**2 + dist_y**2)
            if np.any(dist_arr < self.r_robot):
                hits.add(f"r_{i}")

        # SOFT CIRCLES (Vectorized)
        for i, c in enumerate(self.circles):
            cx, cy, cr = c['x'], c['y'], c['r']
            dist_arr = np.sqrt((pts_x - cx)**2 + (pts_y - cy)**2)
            if np.any(dist_arr < (cr + self.r_robot)):
                hits.add(f"c_{i}")

        return hits

    def construct(self, env_config, already_removed=None):
        bounds = env_config["bounds"]
        xmin, xmax, ymin, ymax = bounds

        if already_removed is None:
            already_removed = set()

        # Store raw data for vectorized math instead of decomposing
        self.walls = env_config.get("walls", [])
        self.rects = env_config["obstacles"].get("rectangles", [])
        self.circles = env_config["obstacles"].get("circles", [])

        nodes = []
        attempts = 0
        buffer = self.r_robot + 0.05
        
        while len(nodes) < self.samples and attempts < self.samples * 30:
            attempts += 1
            x = self.rng.uniform(xmin + buffer, xmax - buffer)
            y = self.rng.uniform(ymin + buffer, ymax - buffer)
            p = [x, y]
            if self.point_valid(p):
                nodes.append(p)

        graph_data = []
        N = len(nodes)
        for i in range(N):
            for j in range(i + 1, N):
                p1, p2 = nodes[i], nodes[j]
                d = np.linalg.norm(np.array(p1) - np.array(p2))
                if d > self.r_connect:
                    continue
                
                hit_set = self.segment_hits(p1, p2)
                if hit_set is None:
                    continue
                    
                violations = len(hit_set - already_removed)
                cost = d + self.mcr_weight * violations
                graph_data.append((i, j, cost, hit_set))

        # We return empty lists for visualizer decomposition models as they are no longer needed
        return nodes, graph_data, [], []
