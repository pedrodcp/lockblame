"""Create, compare and store lock files."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil

import yaml

# saved in the lock, but not compared
NOT_DIMENSIONS = ("hardware.", "adapter.source")

# these can change between training runs even if the weights are the same
NOT_HASHED = ("train_info.json", "README.md")

RESTART_PREFIXES = ("engine.", "base_model.")

KEY_ORDER = (
    "base_model", "adapter", "system_prompt", "chat_template",
    "sampling", "engine", "eval_set", "hardware",
)


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def hash_dir(path: str) -> str:
    lines = []
    for folder, _, files in os.walk(path):
        for name in files:
            if name in NOT_HASHED:
                continue
            full = os.path.join(folder, name)
            rel = os.path.relpath(full, path).replace(os.sep, "/")
            lines.append(f"{rel} {_hash_file(full)}")
    return sha256_bytes("\n".join(sorted(lines)).encode())


def lock_hash(lock: dict) -> str:
    return sha256_bytes(canonical(lock).encode())


def flatten(lock: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in lock.items():
        path = prefix + key
        if isinstance(value, dict):
            flat.update(flatten(value, path + "."))
        else:
            flat[path] = value
    return flat


def is_dimension(path: str) -> bool:
    return not path.startswith(NOT_DIMENSIONS)


def is_restart(path: str) -> bool:
    return path.startswith(RESTART_PREFIXES)


_MISSING = object()


def changes(good: dict, bad: dict) -> list[str]:
    g, b = flatten(good), flatten(bad)
    return sorted(
        path for path in set(g) | set(b)
        if is_dimension(path) and g.get(path, _MISSING) != b.get(path, _MISSING)
    )


def _set(lock: dict, path: str, value) -> None:
    *parents, last = path.split(".")
    for key in parents:
        lock = lock.setdefault(key, {})
    lock[last] = value


def _delete(lock: dict, path: str) -> None:
    *parents, last = path.split(".")
    for key in parents:
        lock = lock.get(key, {})
    lock.pop(last, None)


def mix(good: dict, bad: dict, chosen) -> dict:
    """The good lock, with the chosen changes taken from the bad lock."""
    result = copy.deepcopy(good)
    b = flatten(bad)
    paths = list(chosen)
    if "adapter.digest" in paths:
        paths.append("adapter.source")
    for path in paths:
        if path in b:
            _set(result, path, copy.deepcopy(b[path]))
        else:
            _delete(result, path)
    return result


def overlay(lock: dict, patch: dict) -> dict:
    result = copy.deepcopy(lock)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = overlay(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _sorted(value):
    if not isinstance(value, dict):
        return value
    return {key: _sorted(value[key]) for key in sorted(value)}


def _top_level_rank(key: str):
    if key in KEY_ORDER:
        return (KEY_ORDER.index(key), key)
    return (len(KEY_ORDER), key)


def dumps(lock: dict) -> str:
    ordered = {key: _sorted(lock[key]) for key in sorted(lock, key=_top_level_rank)}
    return yaml.safe_dump(ordered, sort_keys=False, default_flow_style=False)


def dump(lock: dict, path) -> None:
    with open(path, "w") as f:
        f.write(dumps(lock))


def load(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class Store:
    def __init__(self, root=".lockblame"):
        self.root = root

    def _hex(self, digest: str) -> str:
        if not digest.startswith("sha256:"):
            raise ValueError(f"not a sha256 digest: {digest!r}")
        return digest[len("sha256:"):]

    def _blob_path(self, digest: str) -> str:
        return os.path.join(self.root, "blobs", self._hex(digest))

    def _adapter_path(self, digest: str) -> str:
        return os.path.join(self.root, "adapters", self._hex(digest))

    def put_bytes(self, data: bytes) -> str:
        digest = sha256_bytes(data)
        path = self._blob_path(digest)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".tmp", "wb") as f:
                f.write(data)
            os.replace(path + ".tmp", path)
        return digest

    def get_bytes(self, digest: str) -> bytes:
        path = self._blob_path(digest)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{digest} is not in the store at {self.root}")
        with open(path, "rb") as f:
            data = f.read()
        if sha256_bytes(data) != digest:
            raise ValueError(f"{path} does not match its digest: the store is corrupt")
        return data

    def put_text(self, text: str) -> str:
        return self.put_bytes(text.encode("utf-8"))

    def get_text(self, digest: str) -> str:
        return self.get_bytes(digest).decode("utf-8")

    def put_dir(self, path: str) -> str:
        digest = hash_dir(path)
        dest = self._adapter_path(digest)
        if not os.path.exists(dest):
            tmp = dest + ".tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(path, tmp)
            os.rename(tmp, dest)
        return digest

    def dir_path(self, digest: str) -> str:
        path = self._adapter_path(digest)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"adapter {digest} is not in the store at {self.root}")
        return path
