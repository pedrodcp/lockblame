import copy
import shutil
import subprocess

import pytest
import yaml

from lockblame.lock import overlay
from lockblame.release import CHART, ProbeRelease, run as real_run, split_image, values_for

LOCK = {
    "base_model": {"repo": "Qwen/Qwen2.5-1.5B-Instruct",
                   "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"},
    "adapter": {"digest": "sha256:9c0e41", "source": "mlflow:banking-intent/v3"},
    "sampling": {"temperature": 0, "max_tokens": 16},
    "engine": {
        "image": "vllm/vllm-openai:v0.34.0@sha256:abc123",
        "dtype": "half",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.45,
        "max_lora_rank": 16,
    },
}


def test_split_image():
    assert split_image("vllm/vllm-openai:v0.34.0@sha256:abc") == ("vllm/vllm-openai", "v0.34.0@sha256:abc")
    assert split_image("vllm/vllm-openai:v0.34.0") == ("vllm/vllm-openai", "v0.34.0")
    assert split_image("registry:5000/vllm@sha256:abc") == ("registry:5000/vllm", "latest@sha256:abc")


def test_values_for():
    before = copy.deepcopy(LOCK)
    values = values_for(LOCK)
    assert LOCK == before
    assert values["image"] == {"repository": "vllm/vllm-openai", "tag": "v0.34.0@sha256:abc123"}
    assert values["model"]["revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert values["dtype"] == "half"
    assert values["maxModelLen"] == 4096
    assert values["gpuMemoryUtilization"] == 0.45
    assert values["lora"] == {"maxRank": 16}


def test_values_for_refuses_an_unknown_engine_setting():
    with pytest.raises(ValueError, match="engine.enforce_eager"):
        values_for(overlay(LOCK, {"engine": {"enforce_eager": True}}))


class FakeRun:
    def __init__(self, fail_on=None):
        self.calls, self.values, self.fail_on = [], [], fail_on

    def __call__(self, cmd):
        self.calls.append(cmd)
        if "-f" in cmd:
            with open(cmd[cmd.index("-f") + 1]) as f:
                self.values.append(yaml.safe_load(f))
        if self.fail_on and self.fail_on in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return ""


def test_install_restart_and_uninstall():
    run = FakeRun()
    with ProbeRelease(LOCK, chart="/charts/probe", run=run) as release:
        assert run.calls[0][:6] == ["helm", "upgrade", "--install", "lockblame-probe", "/charts/probe", "-n"]
        assert "--wait" in run.calls[0] and "lockblame" in run.calls[0]
        assert run.values[0]["dtype"] == "half"

        assert release.set_engine(overlay(LOCK, {"sampling": {"temperature": 0.7}})) is False
        assert release.set_engine(LOCK) is False
        assert len(run.calls) == 1

        fp32 = overlay(LOCK, {"engine": {"dtype": "float32"}})
        assert release.set_engine(fp32) is True
        assert release.set_engine(fp32) is False
        assert run.values[-1]["dtype"] == "float32"
        assert release.restarts == 1
    assert run.calls[-1] == ["helm", "uninstall", "lockblame-probe", "-n", "lockblame", "--wait"]


def test_every_helm_command_stays_on_our_own_release():
    run = FakeRun()
    with ProbeRelease(LOCK, run=run) as release:
        release.set_engine(overlay(LOCK, {"engine": {"dtype": "float32"}}))
    assert len(run.calls) == 3
    for cmd in run.calls:
        assert "lockblame-probe" in cmd and cmd[cmd.index("-n") + 1] == "lockblame"
    with pytest.raises(TypeError):
        ProbeRelease(LOCK, namespace="inference", name="vllm", run=run)


def test_uninstalls_when_something_fails_inside():
    run = FakeRun()
    with pytest.raises(RuntimeError):
        with ProbeRelease(LOCK, run=run):
            raise RuntimeError("probe crashed")
    assert run.calls[-1][:2] == ["helm", "uninstall"]


def test_uninstalls_when_the_install_fails():
    run = FakeRun(fail_on="upgrade")
    with pytest.raises(subprocess.CalledProcessError):
        with ProbeRelease(LOCK, run=run):
            pass
    assert run.calls[-1][:2] == ["helm", "uninstall"]


def test_a_failed_cleanup_does_not_hide_the_install_error(capsys):
    def run(cmd):
        raise RuntimeError("no GPU slot" if "upgrade" in cmd else "release: not found")

    with pytest.raises(RuntimeError, match="no GPU slot"):
        with ProbeRelease(LOCK, run=run):
            pass
    assert "release: not found" in capsys.readouterr().err


def test_run_shows_what_the_command_printed():
    with pytest.raises(RuntimeError, match="the reason"):
        real_run(["sh", "-c", "echo the reason >&2; exit 1"])


def test_keep_leaves_the_server_running():
    run = FakeRun()
    with ProbeRelease(LOCK, run=run, keep=True):
        pass
    assert not any("uninstall" in c for c in run.calls)


@pytest.mark.skipif(not shutil.which("helm"), reason="needs helm")
def test_the_chart_renders_these_values(tmp_path):
    values = tmp_path / "values.yaml"
    values.write_text(yaml.safe_dump(values_for(overlay(LOCK, {"engine": {"dtype": "float16"}}))))
    out = subprocess.run(["helm", "template", "lockblame-probe", CHART, "-n", "lockblame", "-f", str(values)],
                         check=True, capture_output=True, text=True).stdout
    assert "image: \"vllm/vllm-openai:v0.34.0@sha256:abc123\"" in out
    assert "--dtype=float16" in out and "--max-lora-rank=16" in out
    assert "adapter-sync" not in out
    assert "mountPath: /adapters" in out
