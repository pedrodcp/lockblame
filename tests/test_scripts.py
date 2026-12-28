"""Run the scripts in scripts/ with the real commands and a fake server."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from lockblame.lock import Store, lock_hash
from lockblame.scoreboard import false_blames, found, load_runs, wrong_culprits
from lockblame.task import SYSTEM_PROMPT

ROOT = Path(__file__).parent.parent
MESSAGES = 40

# a made-up model: some changes break 10 of the 40 messages, and one pair does it only together
COMMAND = f"""#!{sys.executable}
import contextlib, os, sys
sys.path.insert(0, {str(ROOT / "src")!r})
from lockblame import cli
from lockblame.probe import CachedProber, FakeProber
from lockblame.release import ProbeRelease
from lockblame.restart import RestartingProber


def right(lock, repeat):
    with open("probes.log", "a") as f:
        f.write("probe\\n")
    if os.path.exists("server-down"):
        raise RuntimeError("the server is down")
    adapter, sampling = lock["adapter"]["source"], lock["sampling"]
    broken = (adapter == "noisy-labels-50" or sampling["max_tokens"] == 4
              or sampling["temperature"] == 0.7
              or (adapter == "noisy-labels-20" and sampling["temperature"] == 0.3))
    wrong = 10 if broken else 0
    return [False] * wrong + [True] * ({MESSAGES} - wrong)


@contextlib.contextmanager
def open_prober(first_lock, store, cache_dir, keep=False):
    with ProbeRelease(first_lock, run=lambda cmd: "", keep=keep) as release:
        yield CachedProber(RestartingProber(FakeProber(right), release), cache_dir), release


cli.open_prober = open_prober
sys.exit(cli.main())
"""


@pytest.fixture
def lab(tmp_path):
    """A folder with prod.lock, its noise band, the fault files and a fake lockblame command."""
    store = Store(str(tmp_path / ".lockblame"))

    def adapter(name):
        folder = tmp_path / "adapters" / name
        folder.mkdir(parents=True)
        (folder / "adapter_model.safetensors").write_text(name)
        return {"digest": store.put_dir(str(folder)), "source": name}

    prod = {
        "base_model": {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "989aa79"},
        "adapter": adapter("prod"),
        "system_prompt": store.put_text(SYSTEM_PROMPT),
        "chat_template": store.put_text("{{ messages }}"),
        "sampling": {"temperature": 0, "max_tokens": 16},
        "engine": {"image": "vllm/vllm-openai:v0.34.0@sha256:aa01", "dtype": "half",
                   "max_model_len": 4096, "gpu_memory_utilization": 0.45, "max_lora_rank": 16},
        "eval_set": store.put_text('{"text": "hi", "label": "card_arrival"}\n' * MESSAGES),
    }
    (tmp_path / "prod.lock").write_text(yaml.safe_dump(prod))
    (tmp_path / "prod.lock.noise.json").write_text(json.dumps({"lock_hash": lock_hash(prod), "band": 2}))

    shutil.copytree(ROOT / "faults", tmp_path / "faults")
    for path in (tmp_path / "faults").glob("*.yaml"):
        if "FILL-IN" in path.read_text():
            path.write_text(yaml.safe_dump({"adapter": adapter(path.stem)}))

    command = tmp_path / "bin" / "lockblame"
    command.parent.mkdir()
    command.write_text(COMMAND)
    command.chmod(0o755)
    return tmp_path


def run(lab, script, **env):
    path = f"{lab / 'bin'}{os.pathsep}{os.environ['PATH']}"
    return subprocess.run(["bash", str(ROOT / "scripts" / script)], cwd=lab, text=True,
                          capture_output=True, env={**os.environ, "PATH": path, **env})


def probes(lab):
    log = lab / "probes.log"
    return len(log.read_text().splitlines()) if log.exists() else 0


def test_alone(lab):
    shutil.copy(ROOT / "faults" / "noisy-labels-10.yaml", lab / "faults")  # not trained yet
    done = run(lab, "alone.sh")
    assert done.returncode == 0, done.stderr
    lines = dict(line.split(": ", 1) for line in done.stdout.splitlines())
    assert len(lines) == 16
    assert lines["noisy-labels-10"].startswith("skipped")
    assert lines["max-tokens-cut"].startswith("10 got worse, 0 got better")
    assert {name for name, line in lines.items() if line.endswith("Verdict: fail")} == {
        "noisy-labels-50", "max-tokens-cut", "temperature-07"}


def test_hidden_and_the_scoreboard(lab):
    done = run(lab, "hidden.sh", ROUNDS="2")
    assert done.returncode == 0, done.stderr
    runs = load_runs(str(lab / "runs"))
    assert len(runs) == 14 and all(len(r["changes"]) == 5 for r in runs)
    assert {r["fault"] for r in runs if found(r) == "yes"} == {
        "noisy-labels-50", "max-tokens-cut", "temperature-07"}
    assert wrong_culprits(runs) == (0, 6)
    assert sum(found(r) == "nothing to find" for r in runs) == 8


def test_hidden_searches_are_not_counted_twice(lab):
    faults = "temperature-07 max-tokens-cut"
    run(lab, "hidden.sh", ROUNDS="1", FAULTS=faults)
    before = probes(lab)
    # as if the second search was cut short
    shutil.rmtree(lab / "runs")
    (lab / ".lockblame" / "hidden" / "max-tokens-cut" / "1" / "done").unlink()
    done = run(lab, "hidden.sh", ROUNDS="1", FAULTS=faults)
    assert done.returncode == 0, done.stderr
    [again] = load_runs(str(lab / "runs"))
    assert again["fault"] == "max-tokens-cut"
    # new probes, not the ones from the search that was cut short
    assert probes(lab) - before == len(again["result"]["probes"])


def test_hidden_needs_four_harmless_changes(lab):
    shutil.copy(ROOT / "faults" / "harmless-adapter-seed.yaml", lab / "faults")  # not trained yet
    done = run(lab, "hidden.sh", ROUNDS="1", FAULTS="temperature-07 max-tokens-cut")
    assert done.returncode == 0, done.stderr
    assert "max-tokens-cut: skipped, fewer than four" in done.stdout
    assert [r["fault"] for r in load_runs(str(lab / "runs"))] == ["temperature-07"]


def test_no_change(lab):
    for _ in range(2):  # the second time, everything is done already
        done = run(lab, "no-change.sh", RUNS="3")
        assert done.returncode == 0, done.stderr
    assert probes(lab) == 6  # two new probes for each run
    assert false_blames(load_runs(str(lab / "runs"))) == (0, 3)


def test_pairs(lab):
    done = run(lab, "pairs.sh")
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [
        "noisy-labels-10: pass | temperature-03: pass | both: pass",
        "noisy-labels-10: pass | prompt-short: pass | both: pass",
        "noisy-labels-20: pass | temperature-03: pass | both: fail",
        "noisy-labels-20: pass | prompt-short: pass | both: pass",
    ]
    before = probes(lab)
    run(lab, "pairs.sh")
    assert probes(lab) == before
    run(lab, "pairs.sh", CACHE=".lockblame/recheck")
    assert probes(lab) == 2 * before


@pytest.mark.parametrize("script", ["alone.sh", "hidden.sh", "no-change.sh", "pairs.sh"])
def test_a_script_stops_at_the_first_error(lab, script):
    (lab / "server-down").touch()
    done = run(lab, script)
    assert done.returncode != 0
    assert "the server is down" in done.stderr
    assert probes(lab) == 1
    assert not (lab / "runs").exists()
