"""
DO NOT MODIFY.
"""

import base64
import hashlib
import os
import pickle
import zlib
import yaml

def _get_key(scene_name: str, length: int = 256) -> bytes:
    h = hashlib.sha256(f"q1_{scene_name}".encode()).digest()
    key = b""
    i = 0
    while len(key) < length:
        key += hashlib.sha256(h + str(i).encode()).digest()
        i += 1
    return key[:length]

def _xor_bytes(data: bytes, key: bytes) -> bytes:
    key_len = len(key)
    return bytes([data[i] ^ key[i % key_len] for i in range(len(data))])

def decrypt(encrypted_str: str, scene_name: str) -> dict:
    encrypted = base64.b64decode(encrypted_str.encode("ascii"))
    key = _get_key(scene_name, len(encrypted))
    compressed = _xor_bytes(encrypted, key)
    data = zlib.decompress(compressed)
    return pickle.loads(data)

def load_scenario(scene_name: str, data_dir: str = "data") -> dict:
    env_path = os.path.join(data_dir, f"{scene_name}.env")
    yaml_path = os.path.join(data_dir, f"{scene_name}.yaml")
    if os.path.exists(env_path):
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
        if scene_name_read is None or encrypted_data is None:
            raise ValueError("Invalid env file format")
        return decrypt(encrypted_data, scene_name_read)
    elif os.path.exists(yaml_path):
        with open(yaml_path, "r") as f:
            return yaml.safe_load(f)

    else:
        raise FileNotFoundError(f"Neither {scene_name}.env nor {scene_name}.yaml found.")