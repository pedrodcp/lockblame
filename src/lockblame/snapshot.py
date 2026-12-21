"""Create a lock from what production is running."""
from __future__ import annotations

import json
import os
import posixpath
import shutil
import subprocess
import tempfile

import requests

from lockblame.task import DEFAULT_SAMPLING, SYSTEM_PROMPT

HUGGING_FACE = "https://huggingface.co"

ENGINE_FLAGS = {
    "--dtype": ("dtype", str),
    "--max-model-len": ("max_model_len", int),
    "--gpu-memory-utilization": ("gpu_memory_utilization", float),
    "--max-lora-rank": ("max_lora_rank", int),
}
# flags that don't change the answers
IGNORED_FLAGS = {"--revision", "--served-model-name", "--host", "--port", "--enable-lora", "--max-loras"}

LIST_MODELS = (
    "import urllib.request; "
    "print(urllib.request.urlopen('http://localhost:8000/v1/models').read().decode())"
)


def run(cmd: list[str]) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{done.stderr.strip()}")
    return done.stdout


def _container(items: list, name: str) -> dict:
    for item in items:
        if item["name"] == name:
            return item
    raise ValueError(f"the pod has no container called {name}")


def _flags(args: list[str]) -> dict:
    flags = {}
    for arg in args:
        name, _, value = arg.partition("=")
        flags[name] = value
    return flags


def lock_from_pod(pod: dict) -> dict:
    vllm = _container(pod["spec"]["containers"], "vllm")
    repo, flags = vllm["args"][0], _flags(vllm["args"][1:])

    revision = flags.get("--revision")
    if not revision:
        raise ValueError("vLLM runs without --revision, so the base model is a name that can move")

    unknown = set(flags) - set(ENGINE_FLAGS) - IGNORED_FLAGS
    if unknown:
        raise ValueError(f"vLLM runs with {sorted(unknown)}: add it to ENGINE_FLAGS or IGNORED_FLAGS")

    engine = {}
    for flag, (key, convert) in ENGINE_FLAGS.items():
        if flag in flags:
            engine[key] = convert(flags[flag])

    status = _container(pod["status"].get("containerStatuses", []), "vllm")
    if "@sha256:" not in status.get("imageID", ""):
        raise ValueError("the vllm container has no image digest yet: is the pod running?")
    tag = vllm["image"].split("@")[0]
    engine["image"] = tag + "@" + status["imageID"].split("@")[1]

    return {"base_model": {"repo": repo, "revision": revision}, "engine": engine}


def _env(container: dict) -> dict:
    return {e["name"]: e.get("value", "") for e in container.get("env", [])}


def _production_adapter(pod: dict, alias="production") -> tuple[str, str]:
    env = _env(_container(pod["spec"]["containers"], "adapter-sync"))
    for pair in env["ADAPTERS"].split(","):
        name, _, wanted = pair.partition("=")
        if wanted == alias:
            return name, env["REGISTERED_MODEL"]
    raise ValueError(f"adapter-sync serves no adapter for the {alias} alias")


def _running_pod(namespace: str, deploy: str, run) -> dict:
    selector = f"app.kubernetes.io/name=vllm,app.kubernetes.io/instance={deploy}"
    pods = json.loads(run(["kubectl", "-n", namespace, "get", "pods", "-l", selector, "-o", "json"]))
    running = [p for p in pods["items"] if p["status"].get("phase") == "Running"]
    if len(running) != 1:
        raise RuntimeError(f"expected one running vLLM pod in {namespace}, found {len(running)}")
    return running[0]


def snapshot(store, namespace="inference", deploy="vllm", eval_path="eval.jsonl",
             run=run, get=requests.get) -> dict:
    pod = _running_pod(namespace, deploy, run)
    name = pod["metadata"]["name"]
    lock = lock_from_pod(pod)
    repo, revision = lock["base_model"]["repo"], lock["base_model"]["revision"]

    served, registered_model = _production_adapter(pod)
    models = json.loads(run(["kubectl", "-n", namespace, "exec", name, "-c", "vllm", "--",
                             "python3", "-c", LIST_MODELS]))
    roots = {m["id"]: m.get("root") for m in models["data"]}
    if served not in roots:
        raise RuntimeError(f"vLLM does not serve an adapter called {served}")
    folder = roots[served]

    tmp = tempfile.mkdtemp()
    try:
        # must not exist yet, kubectl cp creates it
        local = os.path.join(tmp, "adapter")
        run(["kubectl", "cp", "-c", "adapter-sync", f"{namespace}/{name}:{folder}", local])
        adapter_digest = store.put_dir(local)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    url = f"{HUGGING_FACE}/{repo}/resolve/{revision}/tokenizer_config.json"
    response = get(url, timeout=30)
    response.raise_for_status()
    template = response.json().get("chat_template")
    if not isinstance(template, str):
        raise ValueError(f"no single chat_template in {url}")

    with open(eval_path, "rb") as f:
        eval_digest = store.put_bytes(f.read())

    gpu = run(["kubectl", "-n", namespace, "exec", name, "-c", "vllm", "--",
               "nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])

    return {
        "base_model": lock["base_model"],
        "adapter": {
            "digest": adapter_digest,
            "source": f"mlflow:{registered_model}/{posixpath.basename(folder)}",
        },
        "system_prompt": store.put_text(SYSTEM_PROMPT),
        "chat_template": store.put_text(template),
        "sampling": dict(DEFAULT_SAMPLING),
        "engine": lock["engine"],
        "eval_set": eval_digest,
        "hardware": {"gpu": gpu.strip().splitlines()[0]},
    }
