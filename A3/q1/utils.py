import numpy as np
import base64
import hashlib
import zlib
import pickle
import os


def get_key(scene_name, length=256):
    h = hashlib.sha256(f"a3_{scene_name}".encode()).digest()
    key = b""
    i = 0
    while len(key) < length:
        key += hashlib.sha256(h + str(i).encode()).digest()
        i += 1
    return key[:length]


def xor_bytes(data, key):
    key_len = len(key)
    return bytes([data[i] ^ key[i % key_len] for i in range(len(data))])


def load_scene(scene_name, data_dir="data"):
    env_path = os.path.join(data_dir, f"{scene_name}.env")
    with open(env_path, "r") as f:
        lines = f.readlines()
    scene_name_read = None
    encrypted_data = None
    for line in lines:
        line = line.strip()
        if line.startswith("SCENE:"):
            scene_name_read = line[6:]
        elif line.startswith("DATA:"):
            encrypted_data = line[5:]
    encrypted = base64.b64decode(encrypted_data.encode("ascii"))
    key = get_key(scene_name_read, len(encrypted))
    compressed = xor_bytes(encrypted, key)
    data = zlib.decompress(compressed)
    return pickle.loads(data)


def ccw(A, B, C):
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def intersect(A, B, C, D):
    return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)


def point_in_polygon(p, poly):
    x, y = p
    n = len(poly)
    inside = False
    px, py = poly[0]
    for i in range(1, n + 1):
        cx, cy = poly[i % n]
        if ((py > y) != (cy > y)) and (x < (cx - px) * (y - py) / (cy - py) + px):
            inside = not inside
        px, py = cx, cy
    return inside


def check_arm_collision(theta, l1, l2, obstacles):
    x1 = l1 * np.cos(theta[0])
    y1 = l1 * np.sin(theta[0])
    x2 = x1 + l2 * np.cos(theta[0] + theta[1])
    y2 = y1 + l2 * np.sin(theta[0] + theta[1])
    for idx, poly in enumerate(obstacles):
        if point_in_polygon((x1, y1), poly):
            return idx
        if point_in_polygon((x2, y2), poly):
            return idx
        for i in range(len(poly) - 1):
            if intersect((0, 0), (x1, y1), poly[i], poly[i + 1]):
                return idx
            if intersect((x1, y1), (x2, y2), poly[i], poly[i + 1]):
                return idx
    return -1
