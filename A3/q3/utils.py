"""
DO NOT MODIFY.
"""

import base64
import hashlib
import os
import pickle
import zlib


def _get_key(scene_name: str, length: int = 256) -> bytes:
    h = hashlib.sha256(f"a3_{scene_name}_v1".encode()).digest()
    key = b""
    i = 0
    while len(key) < length:
        key += hashlib.sha256(h + str(i).encode()).digest()
        i += 1
    return key[:length]


def _xor_bytes(data: bytes, key: bytes) -> bytes:
    key_len = len(key)
    return bytes([data[i] ^ key[i % key_len] for i in range(len(data))])


def _decrypt(encrypted_str: str, scene_name: str) -> list:
    encrypted = base64.b64decode(encrypted_str.encode("ascii"))
    key = _get_key(scene_name, len(encrypted))
    compressed = _xor_bytes(encrypted, key)
    data = zlib.decompress(compressed)
    return pickle.loads(data)


def load_obstacles(data_dir: str = "data") -> list:
    filepath = os.path.join(data_dir, "obstacles.obs")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Obstacle file not found: {filepath}")

    with open(filepath) as f:
        lines = f.readlines()

    scene_name, encrypted_data = None, None
    for line in lines:
        line = line.strip()
        if line.startswith("SCENE:"):
            scene_name = line[6:]
        elif line.startswith("DATA:"):
            encrypted_data = line[5:]

    if scene_name is None or encrypted_data is None:
        raise ValueError("Invalid obstacle file format")

    raw = _decrypt(encrypted_data, scene_name)
    return [
        {"cx": o[0], "cy": o[1], "radius": o[2], "angle": o[3], "speed": o[4]}
        for o in raw
    ]
