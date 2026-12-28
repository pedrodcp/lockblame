"""A Markdown table from the searches that `lockblame find` saves."""
from __future__ import annotations

import glob
import json
import os

from lockblame.stats import upper_bound


def load_runs(folder: str) -> list[dict]:
    runs = []
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def found(run: dict) -> str:
    culprit = run["result"]["culprit"]
    if not culprit:
        return "no" if run["fault_alone"]["verdict"] == "fail" else "nothing to find"
    return "yes" if set(culprit) <= set(run["fault_changes"]) else "wrong"


def seeded(runs: list[dict]) -> list[dict]:
    return [r for r in runs if r.get("fault")]


def false_blames(runs: list[dict]) -> tuple[int, int]:
    # searches with changes but no --fault are only tries
    no_change = [r for r in runs if not r.get("fault") and not r["changes"]]
    return sum(1 for r in no_change if r["result"]["status"] == "culprit"), len(no_change)


def wrong_culprits(runs: list[dict]) -> tuple[int, int]:
    named = [r for r in seeded(runs) if r["result"]["culprit"]]
    return sum(1 for r in named if found(r) == "wrong"), len(named)


def rate(k: int, n: int, what: str) -> str:
    limit = f" (the true rate can be up to {upper_bound(k, n):.0%})" if n else ""
    return f"{k} in {n} {what}{limit}."


def render(runs: list[dict]) -> str:
    lines = ["| Seeded fault | Drop it causes alone | Found | Probes | Restarts | Minutes |",
             "|---|---|---|---|---|---|"]
    for r in seeded(runs):
        alone = r["fault_alone"]
        points = (alone["accuracy_good"] - alone["accuracy"]) * 100
        lines.append(f"| {r['fault']} | {points:.1f} points ({alone['b']} worse, {alone['c']} better) "
                     f"| {found(r)} | {len(r['result']['probes'])} | {r['restarts']} "
                     f"| {r['seconds'] / 60:.1f} |")
    sizes = " and ".join(str(n) for n in sorted({r["eval_size"] for r in runs}))
    return "\n".join(lines + [
        "",
        "False blames: " + rate(*false_blames(runs), "no-change runs"),
        "",
        "Wrong culprits: " + rate(*wrong_culprits(runs), "searches that named a culprit"),
        "",
        f"Eval set: {sizes} messages.",
    ])
