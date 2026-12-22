"""Install and remove lockblame's own vLLM server."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import yaml

CHART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "charts", "probe")
NAMESPACE = "lockblame"
NAME = "lockblame-probe"

ENGINE_VALUES = {
    "dtype": "dtype",
    "max_model_len": "maxModelLen",
    "gpu_memory_utilization": "gpuMemoryUtilization",
    "max_lora_rank": "maxRank",
}


def run(cmd: list[str]) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{done.stderr.strip()}")
    return done.stdout


def split_image(image: str) -> tuple[str, str]:
    name, _, digest = image.partition("@")
    repo, _, tag = name.rpartition(":")
    # no tag: the colon was part of the registry port
    if not repo or "/" in tag:
        repo, tag = name, "latest"
    return repo, tag + ("@" + digest if digest else "")


def values_for(lock: dict) -> dict:
    engine = dict(lock["engine"])
    unknown = set(engine) - set(ENGINE_VALUES) - {"image"}
    if unknown:
        raise ValueError(f"no chart value for engine.{sorted(unknown)[0]}")
    repo, tag = split_image(engine["image"])
    return {
        "image": {"repository": repo, "tag": tag},
        "model": {"name": lock["base_model"]["repo"], "revision": lock["base_model"]["revision"]},
        "dtype": engine["dtype"],
        "maxModelLen": engine["max_model_len"],
        "gpuMemoryUtilization": engine["gpu_memory_utilization"],
        "lora": {"maxRank": engine["max_lora_rank"]},
    }


class ProbeRelease:
    # fixed, so helm never touches production
    namespace, name = NAMESPACE, NAME

    def __init__(self, lock: dict, chart: str = CHART, run=run, keep: bool = False):
        self.chart, self.run = chart, run
        self.keep = keep
        self.first = values_for(lock)
        self.current = None
        self.restarts = 0

    def _upgrade(self, values: dict):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(values, f)
        try:
            self.run(["helm", "upgrade", "--install", self.name, self.chart,
                      "-n", self.namespace, "--create-namespace",
                      "-f", f.name, "--wait", "--timeout", "20m"])
        finally:
            os.unlink(f.name)
        self.current = values

    def set_engine(self, lock: dict) -> bool:
        values = values_for(lock)
        if values == self.current:
            return False
        self._upgrade(values)
        self.restarts += 1
        return True

    def __enter__(self):
        try:
            self._upgrade(self.first)
        except BaseException:
            # Python doesn't call __exit__ when __enter__ fails
            try:
                self.__exit__()
            except Exception as e:
                print(f"cleanup failed too: {e}", file=sys.stderr)
            raise
        return self

    def __exit__(self, *exc):
        if not self.keep:
            self.run(["helm", "uninstall", self.name, "-n", self.namespace, "--wait"])
        return False
