import os

import pytest

from lockblame.lock import (
    Store, changes, dump, dumps, flatten, hash_dir, is_restart, load, lock_hash, mix, overlay,
)

GOOD = {
    "base_model": {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "989aa79"},
    "adapter": {"digest": "sha256:aaa", "source": "mlflow:banking-intent/v3"},
    "system_prompt": "sha256:p1",
    "sampling": {"temperature": 0, "max_tokens": 16},
    "engine": {"image": "vllm@sha256:i1", "gpu_memory_utilization": 0.45},
    "eval_set": "sha256:e1",
    "hardware": {"gpu": "Tesla T4"},
}
BAD = {
    "base_model": {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "989aa79"},
    "adapter": {"digest": "sha256:bbb", "source": "mlflow:banking-intent/v4"},
    "system_prompt": "sha256:p1",
    "sampling": {"temperature": 0.7, "max_tokens": 16},
    "engine": {"image": "vllm@sha256:i1", "gpu_memory_utilization": 0.45},
    "eval_set": "sha256:e1",
    "hardware": {"gpu": "NVIDIA A10G"},
}


def write(root, files):
    for rel, data in files.items():
        full = os.path.join(root, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(data)


def test_hash_dir_ignores_creation_order(tmp_path):
    files = {"adapter_config.json": b"{}", "sub/weights.safetensors": b"\x00\x01"}
    write(tmp_path / "a", files)
    write(tmp_path / "b", dict(reversed(list(files.items()))))
    assert hash_dir(tmp_path / "a") == hash_dir(tmp_path / "b")


def test_hash_dir_sees_content_and_names(tmp_path):
    write(tmp_path / "a", {"x.bin": b"1"})
    write(tmp_path / "b", {"x.bin": b"2"})
    write(tmp_path / "c", {"y.bin": b"1"})
    assert len({hash_dir(tmp_path / d) for d in "abc"}) == 3


def test_hash_dir_ignores_training_notes(tmp_path):
    write(tmp_path / "a", {"w.safetensors": b"1", "train_info.json": b'{"run_id": "x"}'})
    write(tmp_path / "b", {"w.safetensors": b"1", "train_info.json": b'{"run_id": "y"}'})
    assert hash_dir(tmp_path / "a") == hash_dir(tmp_path / "b")


def test_lock_hash_ignores_key_order():
    shuffled = {k: GOOD[k] for k in reversed(list(GOOD))}
    assert lock_hash(GOOD) == lock_hash(shuffled)
    assert lock_hash(GOOD) != lock_hash(BAD)


def test_flatten():
    assert flatten({"sampling": {"temperature": 0, "max_tokens": 16}, "eval_set": "sha256:e1"}) == {
        "sampling.temperature": 0,
        "sampling.max_tokens": 16,
        "eval_set": "sha256:e1",
    }


def test_changes():
    assert changes(GOOD, GOOD) == []
    assert changes(GOOD, BAD) == ["adapter.digest", "sampling.temperature"]


def test_changes_sees_a_key_on_one_side_only():
    extra = overlay(GOOD, {"engine": {"max_lora_rank": 16}})
    assert changes(GOOD, extra) == ["engine.max_lora_rank"]


def test_mix():
    assert mix(GOOD, BAD, []) == GOOD
    half = mix(GOOD, BAD, ["sampling.temperature"])
    assert half["sampling"]["temperature"] == 0.7
    assert half["adapter"]["digest"] == "sha256:aaa"
    assert GOOD["sampling"]["temperature"] == 0
    half["engine"]["image"] = "changed"
    assert GOOD["engine"]["image"] == "vllm@sha256:i1"


def test_mix_takes_the_adapter_source_with_the_digest():
    mixed = mix(GOOD, BAD, ["adapter.digest"])
    assert mixed["adapter"] == BAD["adapter"]
    assert mixed["hardware"] == GOOD["hardware"]
    assert changes(mix(GOOD, BAD, changes(GOOD, BAD)), BAD) == []


def test_mix_removes_a_key_the_bad_lock_does_not_have():
    extra = overlay(GOOD, {"engine": {"max_lora_rank": 16}})
    assert "max_lora_rank" not in mix(extra, GOOD, ["engine.max_lora_rank"])["engine"]


def test_overlay_merges_nested_keys():
    patched = overlay(GOOD, {"sampling": {"temperature": 0.7}})
    assert patched["sampling"] == {"temperature": 0.7, "max_tokens": 16}
    assert GOOD["sampling"]["temperature"] == 0
    assert changes(GOOD, patched) == ["sampling.temperature"]


def test_is_restart():
    assert is_restart("engine.max_model_len")
    assert is_restart("base_model.revision")
    assert not is_restart("adapter.digest")
    assert not is_restart("sampling.temperature")


def test_dump_and_load(tmp_path):
    path = tmp_path / "good.lock"
    dump(GOOD, path)
    assert load(path) == GOOD
    shuffled = {k: GOOD[k] for k in reversed(list(GOOD))}
    assert dumps(shuffled) == dumps(GOOD)
    assert dumps(GOOD).startswith("base_model:")


def test_store_text_and_bytes(tmp_path):
    store = Store(tmp_path / "store")
    digest = store.put_text("You route customer messages")
    assert digest.startswith("sha256:")
    assert store.put_text("You route customer messages") == digest
    assert store.get_text(digest) == "You route customer messages"
    assert store.get_bytes(store.put_bytes(b"\x00\xff")) == b"\x00\xff"
    with pytest.raises(FileNotFoundError):
        store.get_text("sha256:" + "0" * 64)


def test_store_notices_a_changed_blob(tmp_path):
    store = Store(tmp_path / "store")
    digest = store.put_text("hello")
    with open(tmp_path / "store" / "blobs" / digest[len("sha256:"):], "w") as f:
        f.write("goodbye")
    with pytest.raises(ValueError):
        store.get_text(digest)


def test_store_dir(tmp_path):
    write(tmp_path / "adapter", {"adapter_config.json": b"{}", "adapter_model.safetensors": b"\x01"})
    store = Store(tmp_path / "store")
    digest = store.put_dir(tmp_path / "adapter")
    assert digest == hash_dir(tmp_path / "adapter")
    assert store.put_dir(tmp_path / "adapter") == digest
    assert hash_dir(store.dir_path(digest)) == digest
    with pytest.raises(FileNotFoundError):
        store.dir_path("sha256:" + "0" * 64)
