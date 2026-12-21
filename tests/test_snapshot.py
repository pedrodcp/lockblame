import json
import os

import pytest

from lockblame.lock import Store, hash_dir, lock_hash
from lockblame.snapshot import lock_from_pod, snapshot
from lockblame.task import DEFAULT_SAMPLING, SYSTEM_PROMPT

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
TEMPLATE = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
ADAPTER_FILES = {"adapter_config.json": b'{"r": 16}', "adapter_model.safetensors": b"\x00\x01\x02"}


def load_pod():
    with open(os.path.join(FIXTURES, "pod_vllm.json")) as f:
        return json.load(f)


class FakeKubectl:
    def __init__(self, pod):
        self.pod = pod
        self.calls = []

    def __call__(self, cmd):
        self.calls.append(cmd)
        if "get" in cmd and "pods" in cmd:
            return json.dumps({"kind": "List", "items": [self.pod]})
        if "nvidia-smi" in cmd:
            return "Tesla T4\n"
        if "python3" in cmd:
            return json.dumps({"data": [
                {"id": "qwen2.5-1.5b", "root": "Qwen/Qwen2.5-1.5B-Instruct", "parent": None},
                {"id": "intent", "root": "/adapters/v3", "parent": "qwen2.5-1.5b"},
                {"id": "intent-staging", "root": "/adapters/v4", "parent": "qwen2.5-1.5b"},
            ]})
        if cmd[:2] == ["kubectl", "cp"]:
            dest = cmd[-1]
            os.makedirs(dest)
            for name, data in ADAPTER_FILES.items():
                with open(os.path.join(dest, name), "wb") as f:
                    f.write(data)
            return ""
        raise AssertionError(f"unexpected command: {cmd}")


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def fake_get(urls):
    def get(url, timeout):
        urls.append(url)
        return FakeResponse({"chat_template": TEMPLATE, "model_max_length": 131072})
    return get


def test_lock_from_pod():
    lock = lock_from_pod(load_pod())
    assert lock["base_model"] == {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    }
    assert lock["engine"] == {
        "image": "vllm/vllm-openai:v0.34.0@sha256:" + "1" * 64,
        "dtype": "half",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.45,
        "max_lora_rank": 16,
    }


def test_lock_from_pod_refuses_a_flag_it_does_not_know():
    pod = load_pod()
    pod["spec"]["containers"][0]["args"].append("--enable-prefix-caching")
    with pytest.raises(ValueError, match="enable-prefix-caching"):
        lock_from_pod(pod)


def test_lock_from_pod_needs_a_pinned_revision():
    pod = load_pod()
    args = pod["spec"]["containers"][0]["args"]
    args.remove("--revision=989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    with pytest.raises(ValueError, match="revision"):
        lock_from_pod(pod)


def test_lock_from_pod_needs_an_image_digest():
    pod = load_pod()
    for status in pod["status"]["containerStatuses"]:
        status["imageID"] = ""
    with pytest.raises(ValueError, match="digest"):
        lock_from_pod(pod)


def test_snapshot(tmp_path):
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_bytes(b'{"text": "my card has not arrived", "label": "card_arrival"}\n')
    store = Store(tmp_path / "store")
    kubectl, urls = FakeKubectl(load_pod()), []

    lock = snapshot(store, eval_path=eval_path, run=kubectl, get=fake_get(urls))

    assert lock["base_model"]["revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert lock["adapter"]["source"] == "mlflow:banking-intent/v3"
    assert lock["sampling"] == DEFAULT_SAMPLING
    assert lock["hardware"] == {"gpu": "Tesla T4"}
    assert store.get_text(lock["system_prompt"]) == SYSTEM_PROMPT
    assert store.get_text(lock["chat_template"]) == TEMPLATE
    assert store.get_bytes(lock["eval_set"]) == eval_path.read_bytes()
    adapter = store.dir_path(lock["adapter"]["digest"])
    assert sorted(os.listdir(adapter)) == sorted(ADAPTER_FILES)
    assert hash_dir(adapter) == lock["adapter"]["digest"]
    cp = [c for c in kubectl.calls if c[:2] == ["kubectl", "cp"]][0]
    assert cp[2:5] == ["-c", "adapter-sync", "inference/vllm-7c9d5b8f6d-k2x4q:/adapters/v3"]
    assert urls == [
        "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/"
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306/tokenizer_config.json"
    ]


def test_two_snapshots_of_the_same_cluster_are_the_same(tmp_path):
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_bytes(b"{}\n")
    store = Store(tmp_path / "store")
    one = snapshot(store, eval_path=eval_path, run=FakeKubectl(load_pod()), get=fake_get([]))
    two = snapshot(store, eval_path=eval_path, run=FakeKubectl(load_pod()), get=fake_get([]))
    assert lock_hash(one) == lock_hash(two)


def test_snapshot_needs_one_running_pod(tmp_path):
    pod = load_pod()
    pod["status"]["phase"] = "Pending"
    with pytest.raises(RuntimeError, match="found 0"):
        snapshot(Store(tmp_path / "store"), eval_path=tmp_path / "x", run=FakeKubectl(pod), get=fake_get([]))
