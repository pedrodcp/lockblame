"""Run the eval messages against a lock."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Protocol

import jinja2
import jinja2.sandbox
import requests

from lockblame import release
from lockblame.lock import lock_hash
from lockblame.task import to_label


@dataclass
class ProbeResult:
    outcomes: list[bool]
    seconds: list[float]
    answers: list[str]

    def accuracy(self) -> float:
        return sum(self.outcomes) / len(self.outcomes)

    def p95(self) -> float:
        values = sorted(self.seconds)
        return values[min(len(values) - 1, int(round(0.95 * (len(values) - 1))))]


class Prober(Protocol):
    def run(self, lock: dict, repeat: int = 0) -> ProbeResult: ...


class FakeProber:
    def __init__(self, rule):
        self.rule = rule
        self.calls = 0

    def run(self, lock, repeat=0):
        self.calls += 1
        outcomes = list(self.rule(lock, repeat))
        return ProbeResult(outcomes, [0.1] * len(outcomes), [""] * len(outcomes))


class CachedProber:
    def __init__(self, inner, cache_dir=".lockblame/cache"):
        self.inner, self.cache_dir = inner, cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def run(self, lock, repeat=0):
        key = lock_hash(lock).split(":")[-1]
        path = os.path.join(self.cache_dir, f"{key}-{repeat}.json")
        if os.path.exists(path):
            with open(path) as f:
                return ProbeResult(**json.load(f))
        result = self.inner.run(lock, repeat)
        with open(path + ".tmp", "w") as f:
            json.dump(asdict(result), f)
        os.replace(path + ".tmp", path)
        return result


def render(template: str, system_prompt: str, text: str) -> str:
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(message):
        raise jinja2.TemplateError(message)

    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, indent=None: json.dumps(x, ensure_ascii=False, indent=indent)
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": text}]
    return env.from_string(template).render(messages=messages, add_generation_prompt=True)


def adapter_name(digest: str) -> str:
    return "a-" + digest.split(":")[-1][:6]


class VllmProber:
    def __init__(self, base_url, store, run=release.run, warmup=3, timeout=60):
        self.base_url = base_url.rstrip("/")
        self.store = store
        # fixed, so kubectl never touches production
        self.namespace, self.release = release.NAMESPACE, release.NAME
        self.run_cmd = run
        self.warmup = warmup
        self.timeout = timeout

    def _post(self, path, body):
        r = requests.post(self.base_url + path, json=body, timeout=self.timeout)
        r.raise_for_status()
        return r

    def _pod(self):
        return self.run_cmd([
            "kubectl", "-n", self.namespace, "get", "pod",
            "-l", f"app.kubernetes.io/instance={self.release}",
            "--field-selector=status.phase=Running",
            "-o", "jsonpath={.items[0].metadata.name}"]).strip()

    def _unload(self, name):
        r = requests.post(self.base_url + "/v1/unload_lora_adapter",
                          json={"lora_name": name}, timeout=self.timeout)
        return r.ok

    def _load(self, digest):
        name = adapter_name(digest)
        pod, path = self._pod(), f"/adapters/{name}"
        exec_ = ["kubectl", "-n", self.namespace, "exec", pod, "-c", "vllm", "--"]
        self.run_cmd(exec_ + ["rm", "-rf", path])
        # without --no-preserve the copy fails: the container can't change file owners
        self.run_cmd(["kubectl", "-n", self.namespace, "cp", "--no-preserve=true", "-c", "vllm",
                      self.store.dir_path(digest), f"{pod}:{path}"])
        # a crashed probe may have left it loaded
        self._unload(name)
        self._post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": path})
        return name

    def _complete(self, model, prompt, sampling):
        start = time.monotonic()
        r = self._post("/v1/completions", {
            "model": model, "prompt": prompt, **sampling,
            # the template already added them
            "add_special_tokens": False,
        })
        return r.json()["choices"][0]["text"], time.monotonic() - start

    def run(self, lock, repeat=0):
        rows = [json.loads(line) for line in
                self.store.get_bytes(lock["eval_set"]).decode().splitlines() if line.strip()]
        template = self.store.get_text(lock["chat_template"])
        system_prompt = self.store.get_text(lock["system_prompt"])
        prompts = [render(template, system_prompt, row["text"]) for row in rows]

        name = self._load(lock["adapter"]["digest"])
        try:
            for prompt in prompts[: self.warmup]:
                self._complete(name, prompt, lock["sampling"])
            answers, seconds = [], []
            for prompt in prompts:
                answer, took = self._complete(name, prompt, lock["sampling"])
                answers.append(answer)
                seconds.append(round(took, 3))
        finally:
            self._unload(name)

        outcomes = [to_label(a) == row["label"] for a, row in zip(answers, rows)]
        return ProbeResult(outcomes, seconds, answers)
