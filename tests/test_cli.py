import contextlib
import json
import os
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
import yaml

from lockblame import cli
from lockblame.lock import Store, changes, lock_hash, overlay
from lockblame.probe import CachedProber, FakeProber, render
from lockblame.release import ProbeRelease
from lockblame.restart import RestartingProber
from lockblame.task import SYSTEM_PROMPT

FAULTS = Path(__file__).parent.parent / "faults"
MESSAGES = 40


def fault(name):
    return str(FAULTS / f"{name}.yaml")


def write(lock, path):
    with open(path, "w") as f:
        yaml.safe_dump(lock, f)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A folder with prod.lock and its store, and a fake server.

    lab.breaks(lock) says how many of the 40 messages go wrong.
    """
    monkeypatch.chdir(tmp_path)
    store = Store(".lockblame")
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "adapter_model.safetensors").write_bytes(b"weights")
    rows = "".join(json.dumps({"text": f"message {i}", "label": "card_arrival"}) + "\n"
                   for i in range(MESSAGES))
    prod = {
        "base_model": {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "989aa79"},
        "adapter": {"digest": store.put_dir("adapter"), "source": "mlflow:banking-intent/v3"},
        "system_prompt": store.put_text(SYSTEM_PROMPT),
        "chat_template": store.put_text("{{ messages }}"),
        "sampling": {"temperature": 0, "max_tokens": 16},
        "engine": {"image": "vllm/vllm-openai:v0.34.0@sha256:aa01", "dtype": "half",
                   "max_model_len": 4096, "gpu_memory_utilization": 0.45, "max_lora_rank": 16},
        "eval_set": store.put_text(rows),
        "hardware": {"gpu": "Tesla T4"},
    }
    write(prod, "prod.lock")

    lab = SimpleNamespace(store=store, prod=prod, helm=[], opened=0,
                          breaks=lambda lock: 10 if lock["sampling"]["temperature"] > 0 else 0)

    def rule(lock, repeat):
        wrong = lab.breaks(lock)
        return [False] * wrong + [True] * (MESSAGES - wrong)

    lab.fake = FakeProber(rule)

    @contextlib.contextmanager
    def fake_open_prober(first_lock, store, cache_dir, keep=False):
        lab.opened += 1
        with ProbeRelease(first_lock, run=lambda cmd: lab.helm.append(cmd[1])) as release:
            yield CachedProber(RestartingProber(lab.fake, release), cache_dir), release

    monkeypatch.setattr(cli, "open_prober", fake_open_prober)
    return lab


def apply_faults(capsys, path, *names):
    capsys.readouterr()
    assert cli.main(["apply-fault", "prod.lock"] + [fault(n) for n in names]) == 0
    Path(path).write_text(capsys.readouterr().out)
    return yaml.safe_load(Path(path).read_text())


# fault files

def test_apply_fault_stores_the_text_and_writes_its_digest(lab, capsys):
    bad = apply_faults(capsys, "bad.lock", "prompt-missing-label")
    assert changes(lab.prod, bad) == ["system_prompt"]
    # the same prompt, without one label
    assert lab.store.get_text(bad["system_prompt"]) == SYSTEM_PROMPT.replace("card_arrival\n", "")


def test_apply_fault_refuses_two_files_for_one_change(lab):
    with pytest.raises(SystemExit, match="both change sampling.max_tokens"):
        cli.main(["apply-fault", "prod.lock", fault("max-tokens-cut"), fault("harmless-max-tokens-32")])


def test_apply_fault_refuses_an_adapter_without_a_digest(lab):
    with pytest.raises(SystemExit, match="no adapter digest yet"):
        cli.main(["apply-fault", "prod.lock", fault("noisy-labels-50")])


@pytest.mark.parametrize("path", sorted(FAULTS.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_fault_file_makes_one_change(lab, path):
    if "FILL-IN" in path.read_text():
        patch = yaml.safe_load(path.read_text())
    else:
        patch = cli.load_fault(path, lab.store)
    assert len(changes(lab.prod, overlay(lab.prod, patch))) == 1


def test_the_template_fault_drops_the_system_message(lab):
    patch = cli.load_fault(fault("template-no-system"), lab.store)
    prompt = render(lab.store.get_text(patch["chat_template"]), SYSTEM_PROMPT, "where is my card?")
    assert prompt == "<|im_start|>user\nwhere is my card?<|im_end|>\n<|im_start|>assistant\n"


# probe, noise and compare

def test_add_adapter_prints_the_digest(lab, capsys):
    assert cli.main(["add-adapter", "adapter"]) == 0
    assert capsys.readouterr().out.strip() == lab.prod["adapter"]["digest"]
    with pytest.raises(SystemExit, match="not a folder"):
        cli.main(["add-adapter", "no-such-folder"])


def test_probe_prints_the_wrong_answers(lab, capsys):
    apply_faults(capsys, "hot.lock", "temperature-07")
    assert cli.main(["probe", "hot.lock"]) == 0
    out = capsys.readouterr().out
    assert "accuracy 0.750" in out and "wrong 10 of 40  (10 of them invalid)" in out
    assert "  message 9: ''" in out and "message 10:" not in out


def test_missing_content_stops_before_the_server_starts(lab):
    write(overlay(lab.prod, {"adapter": {"digest": "sha256:9c0e"}}), "bad.lock")
    with pytest.raises(SystemExit, match="bad.lock: adapter sha256:9c0e is not in the store"):
        cli.main(["find", "prod.lock", "bad.lock", "--band", "2"])
    assert lab.opened == 0


@pytest.mark.parametrize("command", ["compare", "find"])
def test_different_eval_sets_stop_before_the_server_starts(lab, command):
    write(overlay(lab.prod, {"eval_set": lab.store.put_text("{}\n")}), "bad.lock")
    with pytest.raises(SystemExit, match="eval sets differ"):
        cli.main([command, "prod.lock", "bad.lock", "--band", "2"])
    assert lab.opened == 0


def test_noise_saves_the_band_and_compare_reads_it(lab, capsys):
    with pytest.raises(SystemExit, match="No noise band"):
        cli.main(["compare", "prod.lock", "prod.lock"])

    assert cli.main(["noise", "prod.lock", "--runs", "3"]) == 0
    assert lab.fake.calls == 3
    saved = json.loads(Path("prod.lock.noise.json").read_text())
    assert saved["band"] == 0 and saved["lock_hash"] == lock_hash(lab.prod)

    # two new runs, not the ones noise did
    assert cli.main(["compare", "prod.lock", "prod.lock"]) == 0
    assert lab.fake.calls == 5
    assert "Verdict: pass" in capsys.readouterr().out

    apply_faults(capsys, "hot.lock", "temperature-07")
    assert cli.main(["compare", "prod.lock", "hot.lock"]) == 1
    out = capsys.readouterr().out
    assert "10 got worse, 0 got better" in out and "Verdict: fail" in out


def test_noise_needs_two_runs(lab):
    with pytest.raises(SystemExit, match="2 or more"):
        cli.main(["noise", "prod.lock", "--runs", "1"])
    assert lab.opened == 0


def test_an_old_noise_band_is_refused(lab):
    cli.main(["noise", "prod.lock", "--runs", "2"])
    write(overlay(lab.prod, {"sampling": {"max_tokens": 8}}), "prod.lock")
    with pytest.raises(SystemExit, match="changed after its noise band"):
        cli.main(["compare", "prod.lock", "prod.lock"])


def test_latency_is_never_cached(lab, monkeypatch, capsys):
    apply_faults(capsys, "slow.lock", "harmless-max-tokens-32")
    run = lab.fake.run

    def slower(lock, repeat=0):
        result = run(lock, repeat)
        if lock["sampling"]["max_tokens"] == 32:
            result.seconds = [0.2] * MESSAGES
        return result

    monkeypatch.setattr(lab.fake, "run", slower)
    args = ["compare", "prod.lock", "slow.lock", "--band", "2"]
    assert cli.main(args) == 0
    for _ in range(2):
        before = lab.fake.calls
        assert cli.main(args + ["--latency"]) == 1
        assert lab.fake.calls == before + 3
    out = capsys.readouterr().out
    assert "Latency: fail" in out and "Verdict: pass" in out


# find

ENGINE_CHANGES = ["harmless-memory-040", "harmless-lora-rank-32", "harmless-context-3072"]


def saved_run(folder):
    [path] = Path(folder).glob("*.json")
    return json.loads(path.read_text())


def test_find_saves_the_search(lab, capsys):
    apply_faults(capsys, "bad.lock", "temperature-07", "harmless-max-tokens-32")
    assert cli.main(["find", "prod.lock", "bad.lock", "--band", "2"]) == 0
    out = capsys.readouterr().out
    assert "2 changes between prod.lock and bad.lock" in out
    assert "sampling.temperature  0 -> 0.7" in out
    assert "Culprit: sampling.temperature\n" in out
    assert "10 worse and 0 better" in out

    run = saved_run("runs")
    assert run["result"]["culprit"] == ["sampling.temperature"]
    assert run["restarts"] == 0 and run["eval_size"] == MESSAGES
    assert run["changes"] == ["sampling.max_tokens", "sampling.temperature"]


def test_find_records_the_seeded_fault(lab, capsys):
    apply_faults(capsys, "bad.lock", "temperature-07", *ENGINE_CHANGES)
    find = ["find", "prod.lock", "bad.lock", "--band", "2", "--by-cost"]
    assert cli.main(["--cache", "cache-1"] + find + ["--runs-dir", "plain"]) == 0
    assert cli.main(["--cache", "cache-2"] + find + ["--fault", fault("temperature-07")]) == 0
    plain, run = saved_run("plain"), saved_run("runs")
    assert plain["fault"] is None and plain["fault_alone"] is None
    assert run["fault"] == "temperature-07" and run["fault_changes"] == ["sampling.temperature"]
    assert run["fault_alone"] == {"accuracy_good": 1.0, "accuracy": 0.75, "b": 10, "c": 0,
                                  "verdict": "fail"}
    assert run["result"] == plain["result"]  # --fault gives the search no hint


def test_measuring_the_fault_alone_is_not_a_cost_of_the_search(lab, capsys):
    # nothing breaks, so the search never probes the engine fault alone: that needs a restart
    apply_faults(capsys, "bad.lock", "engine-memory-030", "harmless-lora-rank-32")
    cli.main(["find", "prod.lock", "bad.lock", "--band", "2", "--fault", fault("engine-memory-030")])
    run = saved_run("runs")
    assert run["restarts"] == 1 and len(run["result"]["probes"]) == 2
    assert lab.fake.calls == 3
    assert run["fault_alone"]["verdict"] == "pass"


def test_find_refuses_a_fault_that_is_not_in_the_bad_lock(lab, capsys):
    apply_faults(capsys, "bad.lock", "temperature-03")
    with pytest.raises(SystemExit, match="sampling.temperature differs"):
        cli.main(["find", "prod.lock", "bad.lock", "--band", "2", "--fault", fault("temperature-07")])
    with pytest.raises(SystemExit, match="good lock already has"):
        cli.main(["find", "bad.lock", "bad.lock", "--band", "2", "--fault", fault("temperature-03")])
    assert lab.opened == 0


def test_scoreboard_reads_the_saved_searches(lab, capsys):
    apply_faults(capsys, "bad.lock", "temperature-07", "harmless-max-tokens-32")
    cli.main(["find", "prod.lock", "bad.lock", "--band", "2", "--fault", fault("temperature-07")])
    cli.main(["find", "prod.lock", "prod.lock", "--band", "2"])
    capsys.readouterr()
    assert cli.main(["scoreboard"]) == 0
    out = capsys.readouterr().out
    assert "| temperature-07 | 25.0 points (10 worse, 0 better) | yes |" in out
    assert "False blames: 0 in 1 no-change runs" in out


def test_scoreboard_needs_searches(lab):
    with pytest.raises(SystemExit, match="No searches in runs"):
        cli.main(["scoreboard"])


def test_find_shows_an_interaction(lab, capsys):
    apply_faults(capsys, "bad.lock", "temperature-07", "prompt-short", "harmless-max-tokens-32")
    lab.breaks = lambda lock: 10 if (lock["sampling"]["temperature"] > 0
                                     and lock["system_prompt"] != lab.prod["system_prompt"]) else 0
    cli.main(["find", "prod.lock", "bad.lock", "--band", "2"])
    out = capsys.readouterr().out
    assert "Culprit: sampling.temperature + system_prompt (interaction)" in out
    assert "together" in out and "Cleared: sampling.max_tokens" in out


def test_find_the_same_lock_twice(lab, capsys):
    assert cli.main(["find", "prod.lock", "prod.lock", "--band", "2"]) == 0
    assert "No regression" in capsys.readouterr().out
    assert lab.fake.calls == 2


def test_noise_above_the_band_is_a_false_blame(lab, capsys):
    calls = iter([0, 10])
    lab.breaks = lambda lock: next(calls)
    cli.main(["find", "prod.lock", "prod.lock", "--band", "2"])
    out = capsys.readouterr().out
    assert "False blame" in out and "Culprit" not in out


def test_by_cost_finds_a_cheap_culprit_with_one_restart(lab, capsys):
    apply_faults(capsys, "bad.lock", "max-tokens-cut", "temperature-03", *ENGINE_CHANGES)
    lab.breaks = lambda lock: 10 if lock["sampling"]["max_tokens"] == 4 else 0
    find = ["find", "prod.lock", "bad.lock", "--band", "2"]
    cli.main(["--cache", "cache-1"] + find + ["--runs-dir", "plain"])
    cli.main(["--cache", "cache-2"] + find + ["--runs-dir", "by-cost", "--by-cost"])
    plain, by_cost = saved_run("plain"), saved_run("by-cost")
    assert plain["result"]["culprit"] == by_cost["result"]["culprit"] == ["sampling.max_tokens"]
    assert (len(plain["result"]["probes"]), plain["restarts"]) == (7, 4)
    assert (len(by_cost["result"]["probes"]), by_cost["restarts"]) == (4, 1)


def test_the_server_is_removed_when_a_probe_crashes(lab):
    def crash(lock):
        raise RuntimeError("probe crashed")

    lab.breaks = crash
    with pytest.raises(RuntimeError, match="probe crashed"):
        cli.main(["probe", "prod.lock"])
    assert lab.helm == ["upgrade", "uninstall"]


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_the_server_is_removed_when_the_command_is_killed(lab, sig):
    lab.breaks = lambda lock: os.kill(os.getpid(), sig)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["probe", "prod.lock"])
    assert stopped.value.code == 128 + sig
    assert lab.helm == ["upgrade", "uninstall"]


# the port-forward

class FakeProc:
    def __init__(self, exits=False):
        self.stopped = exits

    def poll(self):
        return 1 if self.stopped else None

    def terminate(self):
        self.stopped = True

    def wait(self, timeout=None):
        return 0


@pytest.fixture
def forward(monkeypatch):
    """Makes a PortForward with fake processes. answers are the /health replies, in order."""
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    monkeypatch.setattr(cli, "port_in_use", lambda port: False)

    def make(answers, exits=False):
        procs, replies = [], iter(answers)

        def popen(cmd, **kwargs):
            procs.append(FakeProc(exits))
            return procs[-1]

        def get(url, timeout):
            reply = next(replies)
            if isinstance(reply, BaseException):
                raise reply
            return SimpleNamespace(ok=reply)

        return cli.PortForward("lockblame", "lockblame-probe", popen=popen, get=get), procs

    return make


def test_port_forward_waits_and_restarts(forward):
    fwd, procs = forward([requests.ConnectionError(), False, True, True])
    assert fwd.cmd == ["kubectl", "-n", "lockblame", "port-forward", "svc/lockblame-probe", "8001:8000"]
    with fwd:
        fwd.restart()
        assert [p.stopped for p in procs] == [True, False]
    assert procs[1].stopped


def test_port_forward_reports_when_kubectl_stops(forward):
    fwd, _ = forward([], exits=True)
    with pytest.raises(RuntimeError, match="kubectl -n lockblame port-forward"):
        fwd.start()


def test_port_forward_is_stopped_when_the_wait_is_interrupted(forward):
    fwd, procs = forward([KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        with fwd:
            pass
    assert procs[0].stopped


def test_port_forward_refuses_a_busy_port(forward, monkeypatch):
    fwd, procs = forward([True])
    monkeypatch.setattr(cli, "port_in_use", lambda port: True)
    with pytest.raises(RuntimeError, match="port 8001 is in use"):
        fwd.start()
    assert procs == []
