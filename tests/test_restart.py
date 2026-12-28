from lockblame.lock import overlay
from lockblame.probe import CachedProber, FakeProber
from lockblame.release import ProbeRelease
from lockblame.restart import RestartingProber

GOOD = {
    "base_model": {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "989aa79"},
    "adapter": {"digest": "sha256:1f3a", "source": "mlflow:banking-intent/v3"},
    "sampling": {"temperature": 0, "max_tokens": 16},
    "engine": {"image": "vllm/vllm-openai:v0.34.0@sha256:aa01", "dtype": "half",
               "max_model_len": 4096, "gpu_memory_utilization": 0.45, "max_lora_rank": 16},
}
HOT = overlay(GOOD, {"sampling": {"temperature": 0.7}})
LOW_MEMORY = overlay(GOOD, {"engine": {"gpu_memory_utilization": 0.40}})


def right(lock, repeat):
    return [True]


def test_cheap_changes_never_restart():
    inner = FakeProber(right)
    with ProbeRelease(GOOD, run=lambda cmd: "") as release:
        prober = RestartingProber(inner, release)
        for lock in (GOOD, HOT, overlay(GOOD, {"adapter": {"digest": "sha256:9c0e"}})):
            prober.run(lock)
    assert release.restarts == 0
    assert inner.calls == 3


def test_a_new_engine_restarts_once_and_reconnects_before_the_probe():
    events = []

    def run(cmd):
        events.append(cmd[1])
        return ""

    def rule(lock, repeat):
        events.append("probe")
        return [True]

    with ProbeRelease(GOOD, run=run) as release:
        prober = RestartingProber(FakeProber(rule), release, on_restart=lambda: events.append("reconnect"))
        prober.run(LOW_MEMORY)
        prober.run(overlay(LOW_MEMORY, {"sampling": {"temperature": 0.7}}))  # the same engine
        prober.run(GOOD)
    assert events == ["upgrade",
                      "upgrade", "reconnect", "probe",
                      "probe",
                      "upgrade", "reconnect", "probe",
                      "uninstall"]
    assert release.restarts == 2


def test_a_cached_answer_never_restarts(tmp_path):
    with ProbeRelease(GOOD, run=lambda cmd: "") as release:
        prober = CachedProber(RestartingProber(FakeProber(right), release), str(tmp_path))
        for lock in (GOOD, LOW_MEMORY, GOOD, LOW_MEMORY):
            prober.run(lock)
    assert release.restarts == 1
