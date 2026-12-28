"""The lockblame command.

    lockblame snapshot --eval eval.jsonl > prod.lock
    lockblame noise prod.lock --runs 5
    lockblame compare prod.lock bad.lock
    lockblame find prod.lock bad.lock --by-cost
    lockblame scoreboard runs

Commands that probe install lockblame's own vLLM server and remove it at the end,
also after an error or Ctrl-C. --keep leaves it running for the next command.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import json
import os
import signal
import socket
import subprocess
import sys
import time

import requests
import yaml

from lockblame import __version__
from lockblame import lock as lockfile
from lockblame.lock import Store, changes, flatten, is_dimension, lock_hash, mix, overlay
from lockblame.probe import CachedProber, VllmProber
from lockblame.release import ProbeRelease, values_for
from lockblame.restart import RestartingProber
from lockblame.scoreboard import load_runs, render
from lockblame.search import find
from lockblame.snapshot import snapshot
from lockblame.stats import discordant, latency_verdict, mcnemar_p, most_flips, noise_band, verdict
from lockblame.task import to_label

# not 8000, which is easy to mix up with a port-forward to production
LOCAL_PORT = 8001

# compare and find use repeats 0 to 2. noise starts here, so they never share a cached run
NOISE_REPEATS = 100

# a fault file can hold the text itself, a lock only holds its digest
TEXT_KEYS = {"system_prompt_text": "system_prompt", "chat_template_text": "chat_template"}


def port_in_use(port: int) -> bool:
    try:
        socket.create_connection(("localhost", port), timeout=1).close()
        return True
    except OSError:
        return False


class PortForward:
    """kubectl port-forward to the probe server, as a child process."""

    def __init__(self, namespace, service, local_port=LOCAL_PORT,
                 popen=subprocess.Popen, get=requests.get, timeout=60):
        self.cmd = ["kubectl", "-n", namespace, "port-forward", f"svc/{service}", f"{local_port}:8000"]
        self.url = f"http://localhost:{local_port}"
        self.local_port = local_port
        self.popen, self.get, self.timeout = popen, get, timeout
        self.proc = None

    def start(self):
        # otherwise /health could be answered by some other server on this port
        if port_in_use(self.local_port):
            raise RuntimeError(f"port {self.local_port} is in use. Stop the other port-forward first.")
        self.proc = self.popen(self.cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self._wait_until_healthy()
        except BaseException:
            # Python doesn't call __exit__ when __enter__ fails
            self.stop()
            raise

    def _wait_until_healthy(self):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"port-forward stopped. Run it by hand to see why: {' '.join(self.cmd)}")
            try:
                if self.get(self.url + "/health", timeout=2).ok:
                    return
            except requests.RequestException:
                pass  # not listening yet
            time.sleep(1)
        raise RuntimeError(f"no answer from {self.url}/health in {self.timeout} s")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def restart(self):
        self.stop()
        self.start()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False


@contextlib.contextmanager
def open_prober(first_lock, store, cache_dir, keep=False):
    """The real prober and its release. The server starts with first_lock's engine."""
    with ProbeRelease(first_lock, keep=keep) as release, \
            PortForward(release.namespace, release.name) as forward:
        prober = RestartingProber(VllmProber(forward.url, store), release, on_restart=forward.restart)
        yield CachedProber(prober, cache_dir), release


def load_lock(path, store) -> dict:
    """Load a lock and check that the store has its content, before a GPU server starts."""
    lock = lockfile.load(path)
    try:
        for key in ("system_prompt", "chat_template", "eval_set"):
            store.get_bytes(lock[key])
        store.dir_path(lock["adapter"]["digest"])
    except FileNotFoundError as e:
        sys.exit(f"{path}: {e}")
    return lock


def load_pair(args, store) -> tuple[dict, dict]:
    good, bad = load_lock(args.good, store), load_lock(args.bad, store)
    if good["eval_set"] != bad["eval_set"]:
        sys.exit("The eval sets differ, so the answers can't be compared message by message.")
    return good, bad


def noise_path(lock_path) -> str:
    return lock_path + ".noise.json"


def read_band(args, good) -> int:
    if args.band is not None:
        return args.band
    path = noise_path(args.good)
    if not os.path.exists(path):
        sys.exit(f"No noise band for {args.good}. Run `lockblame noise {args.good}` first, or pass --band N.")
    with open(path) as f:
        saved = json.load(f)
    if saved["lock_hash"] != lock_hash(good):
        sys.exit(f"{args.good} changed after its noise band was measured. "
                 f"Run `lockblame noise {args.good}` again.")
    return saved["band"]


def load_fault(path, store) -> dict:
    """A fault file as a patch for a lock."""
    with open(path) as f:
        patch = yaml.safe_load(f) or {}
    for text_key, key in TEXT_KEYS.items():
        if text_key in patch:
            patch[key] = store.put_text(patch.pop(text_key))
    if "FILL-IN" in json.dumps(patch):
        sys.exit(f"{path} has no adapter digest yet. Train the adapter, then fill in its digest.")
    return patch


def cmd_snapshot(args, store):
    lock = snapshot(store, namespace=args.namespace, deploy=args.deploy, eval_path=args.eval)
    sys.stdout.write(lockfile.dumps(lock))
    return 0


def cmd_add_adapter(args, store):
    if not os.path.isdir(args.dir):
        sys.exit(f"{args.dir} is not a folder")
    print(store.put_dir(args.dir))
    return 0


def cmd_probe(args, store):
    lock = load_lock(args.lock, store)
    with open_prober(lock, store, args.cache, args.keep) as (prober, _):
        result = prober.run(lock, args.repeat)
    wrong = [(i, a) for i, (ok, a) in enumerate(zip(result.outcomes, result.answers)) if not ok]
    invalid = sum(1 for _, a in wrong if to_label(a) == "invalid")
    print(f"accuracy {result.accuracy():.3f}  p95 {result.p95():.3f} s  "
          f"wrong {len(wrong)} of {len(result.outcomes)}  ({invalid} of them invalid)")
    for i, answer in wrong:
        print(f"  message {i}: {answer!r}")
    return 0


def cmd_noise(args, store):
    if args.runs < 2:
        sys.exit("--runs must be 2 or more: one run has nothing to be compared with")
    lock = load_lock(args.lock, store)
    results = []
    with open_prober(lock, store, args.cache, args.keep) as (prober, _):
        for i in range(args.runs):
            result = prober.run(lock, NOISE_REPEATS + i)
            results.append(result)
            print(f"run {i + 1}/{args.runs}  accuracy {result.accuracy():.3f}  p95 {result.p95():.3f} s",
                  flush=True)
    outcomes = [r.outcomes for r in results]
    p95 = [r.p95() for r in results]
    band, flips, size = noise_band(outcomes), most_flips(outcomes), len(outcomes[0])
    print(f"Noise band: {band} of {size} messages, net, between identical runs")
    print(f"At most {flips} messages flipped between two runs, in both directions")
    print(f"p95 between {min(p95):.3f} s and {max(p95):.3f} s")
    with open(noise_path(args.lock), "w") as f:
        json.dump({"lock": args.lock, "lock_hash": lock_hash(lock), "runs": args.runs,
                   "band": band, "flips": flips, "eval_size": size,
                   "accuracy": [r.accuracy() for r in results], "p95": p95}, f, indent=2)
    print(f"Saved to {noise_path(args.lock)}")
    return 0


def cmd_compare(args, store):
    good, bad = load_pair(args, store)
    band = read_band(args, good)
    # the same lock twice needs its own repeat, or the cache answers the second run
    bad_repeat = 1 if lock_hash(good) == lock_hash(bad) else 0
    after = None
    with open_prober(good, store, args.cache, args.keep) as (prober, _):
        if args.latency:
            prober = prober.inner  # no cache: times only compare inside one session
        before = prober.run(good, 0)
        changed = prober.run(bad, bad_repeat)
        if args.latency:
            after = prober.run(good, bad_repeat + 1)

    rows = [(args.good, before), (args.bad, changed)]
    if after:
        rows.append((args.good + " again", after))
    width = max(len(name) for name, _ in rows)
    for name, result in rows:
        print(f"{name:<{width}}  accuracy {result.accuracy():.3f}  p95 {result.p95():.3f} s")

    b, c = discordant(before.outcomes, changed.outcomes)
    print(f"{b} got worse, {c} got better (p = {mcnemar_p(b, c):.4f}, noise band {band})")
    verdicts = [verdict(before.outcomes, changed.outcomes, band, args.alpha)]
    if after:
        verdicts.append(latency_verdict(before.p95(), changed.p95(), after.p95()))
        print(f"Latency: {verdicts[1]}")
    print(f"Verdict: {verdicts[0]}")
    # a fail makes a workflow step red
    return 1 if "fail" in verdicts else 0


def short(value) -> str:
    """sha256:1f3a41c0... -> sha256:1f3a..."""
    if value is None:
        return "(none)"
    head, sep, digest = str(value).partition("sha256:")
    return f"{head}{sep}{digest[:4]}..." if sep else head


def print_result(result, names):
    total = len(result.probes)
    for i, p in enumerate(result.probes, 1):
        if p["verdict"] == "reference":
            label = "good lock"
        elif not p["changes"]:
            label = "good lock again"
        elif len(p["changes"]) == len(names) > 1:
            label = f"all {len(names)} changes"
        else:
            label = ", ".join(p["changes"])
        print(f"probe {i}/{total}  {label:<44} {p['accuracy']:.3f}  {p['verdict']}")
    print()

    if result.status == "no regression":
        print("No regression: the bad lock is not worse than the good lock beyond the noise band.")
        return
    if not result.culprit:
        print("False blame: the locks are the same, but the second run failed. The noise band is too small.")
        return

    rows = [(f"{name} alone", [name]) for name in result.culprit]
    if len(result.culprit) > 1:
        rows.append(("together", result.culprit))
    print(f"Culprit: {' + '.join(result.culprit)}" + (" (interaction)" if len(rows) > 1 else ""))
    asked = {frozenset(p["changes"]): p for p in result.probes}
    width = max(len(label) for label, _ in rows)
    for label, subset in rows:
        p = asked[frozenset(subset)]
        print(f"  {label:<{width}}  {p['accuracy']:.3f}  {p['verdict']}, {p['b']} worse and {p['c']} better")
    print(f"Cleared: {', '.join(result.cleared) or 'none'}")
    if result.not_tested:
        print(f"Not tested: {', '.join(result.not_tested)}")


def save_run(folder, started, run) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, started.strftime("%Y-%m-%dT%H-%M-%S.%f") + ".json")
    with open(path, "x") as f:  # x: never overwrite another run
        json.dump(run, f, indent=2)
    return path


def load_seeded(paths, bad, store) -> list[str]:
    """The changes that the fault files make. The bad lock must have all of them."""
    lock = bad
    names = set()
    for path in paths:
        patch = load_fault(path, store)
        names.update(filter(is_dimension, flatten(patch)))
        lock = overlay(lock, patch)
    if changes(lock, bad):
        sys.exit(f"The bad lock does not have the seeded fault: {', '.join(changes(lock, bad))} differs.")
    return sorted(names)


def measure_alone(good, bad, seeded, prober, band, alpha) -> dict:
    """The good lock with only the seeded fault. Often the search has already probed it."""
    before = prober.run(good, 0)
    alone = prober.run(mix(good, bad, seeded), 0)
    b, c = discordant(before.outcomes, alone.outcomes)
    return {"accuracy_good": before.accuracy(), "accuracy": alone.accuracy(), "b": b, "c": c,
            "verdict": verdict(before.outcomes, alone.outcomes, band, alpha)}


def cmd_find(args, store):
    good, bad = load_pair(args, store)
    band = read_band(args, good)
    names = changes(good, bad)
    seeded = load_seeded(args.fault, bad, store)
    if not set(seeded) <= set(names):
        sys.exit("The good lock already has the seeded fault.")
    size = sum(1 for line in store.get_text(good["eval_set"]).splitlines() if line.strip())

    print(f"{len(names)} changes between {args.good} and {args.bad}")
    old, new = flatten(good), flatten(bad)
    width = max((len(n) for n in names), default=0)
    for name in names:
        print(f"  {name:<{width}}  {short(old.get(name))} -> {short(new.get(name))}")
    print(f"Noise band: {band} of {size} messages, net, between identical runs\n", flush=True)

    # Start on the bad engine and probe the bad lock first. The search then finds that
    # answer in the cache, so it needs one restart (to the good engine) and not two.
    bad_end = mix(good, bad, names)
    bad_first = values_for(good) != values_for(bad_end)

    started = datetime.datetime.now(datetime.timezone.utc)
    clock = time.monotonic()
    with open_prober(bad_end if bad_first else good, store, args.cache, args.keep) as (prober, release):
        if bad_first:
            prober.run(bad_end, 0)
        result = find(good, bad, prober, band, args.alpha, by_cost=args.by_cost)
        # stop counting here: measuring the fault alone is not part of the search
        restarts, seconds = release.restarts, time.monotonic() - clock
        alone = measure_alone(good, bad, seeded, prober, band, args.alpha) if seeded else None

    print_result(result, names)
    print(f"{len(result.probes)} probes, {restarts} restart{'' if restarts == 1 else 's'}, {seconds / 60:.0f} min")
    path = save_run(args.runs_dir, started, {
        "version": 1,
        "started": started.isoformat(timespec="seconds"),
        "seconds": round(seconds, 1),
        "good": {"file": args.good, "hash": lock_hash(good)},
        "bad": {"file": args.bad, "hash": lock_hash(bad)},
        "fault": " + ".join(os.path.splitext(os.path.basename(p))[0] for p in args.fault) or None,
        "fault_changes": seeded,
        "fault_alone": alone,
        "changes": names,
        "band": band, "alpha": args.alpha, "by_cost": args.by_cost,
        "eval_size": size,
        "restarts": restarts,
        "result": dataclasses.asdict(result),
    })
    print(f"Saved to {path}")
    return 0


def cmd_apply_fault(args, store):
    lock = lockfile.load(args.lock)
    changed_by = {}
    for path in args.faults:
        patch = load_fault(path, store)
        for name in filter(is_dimension, flatten(patch)):
            if name in changed_by:
                sys.exit(f"{changed_by[name]} and {path} both change {name}")
            changed_by[name] = path
        lock = overlay(lock, patch)
    sys.stdout.write(lockfile.dumps(lock))
    return 0


def cmd_scoreboard(args, store):
    runs = load_runs(args.folder)
    if not runs:
        sys.exit(f"No searches in {args.folder}. `lockblame find` saves them there.")
    print(render(runs))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="lockblame", description="Finds which change to an LLM serving stack broke a release.")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--store", default=".lockblame", help="where prompts, templates and adapters are kept")
    ap.add_argument("--cache", default=".lockblame/cache", help="where probe results are kept")
    ap.add_argument("--keep", action="store_true", help="leave the probe server running at the end")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("snapshot", help="print a lock of what production serves now")
    p.add_argument("--eval", required=True, help="the eval.jsonl to record in the lock")
    p.add_argument("--namespace", default="inference")
    p.add_argument("--deploy", default="vllm")
    p.set_defaults(func=cmd_snapshot)

    p = sub.add_parser("add-adapter", help="copy an adapter folder to the store and print its digest")
    p.add_argument("dir")
    p.set_defaults(func=cmd_add_adapter)

    p = sub.add_parser("probe", help="run the eval set once against a lock")
    p.add_argument("lock")
    p.add_argument("--repeat", type=int, default=0, help="another number is another run, not a cached one")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("noise", help="run a lock several times and save its noise band")
    p.add_argument("lock")
    p.add_argument("--runs", type=int, default=5)
    p.set_defaults(func=cmd_noise)

    pair = argparse.ArgumentParser(add_help=False)
    pair.add_argument("good")
    pair.add_argument("bad")
    pair.add_argument("--band", type=int, help="use this noise band, not the saved one")
    pair.add_argument("--alpha", type=float, default=0.05)

    p = sub.add_parser("compare", parents=[pair], help="pass, fail or within noise (exit code 1 on fail)")
    p.add_argument("--latency", action="store_true", help="judge p95 too: good, bad, then good again")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("find", parents=[pair], help="find the changes that cause the regression")
    p.add_argument("--by-cost", action="store_true", help="try the changes that need no restart first")
    p.add_argument("--fault", action="append", default=[], metavar="FILE",
                   help="a fault file that is in the bad lock, for the scoreboard. "
                        "The search does not use it. Can be given more than once")
    p.add_argument("--runs-dir", default="runs", help="where the search is saved")
    p.set_defaults(func=cmd_find)

    p = sub.add_parser("apply-fault", help="print a lock with fault files applied")
    p.add_argument("lock")
    p.add_argument("faults", nargs="+")
    p.set_defaults(func=cmd_apply_fault)

    p = sub.add_parser("scoreboard", help="print a Markdown table of the saved searches")
    p.add_argument("folder", nargs="?", default="runs")
    p.set_defaults(func=cmd_scoreboard)
    return ap


def main(argv: list[str] | None = None) -> int:
    # `kill` and a closed terminal end Python without cleanup, and the server would keep its GPU
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda number, _: sys.exit(128 + number))
    args = build_parser().parse_args(argv)
    return args.func(args, Store(args.store))


if __name__ == "__main__":
    sys.exit(main())
