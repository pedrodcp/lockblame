"""The scoreboard: what lockblame found, what it blamed wrongly, and what it cost.

It reads the files that `lockblame find` saves in runs/, one per search.
"""
from __future__ import annotations

import glob
import json
import os

from lockblame.stats import upper_bound


def load_runs(folder: str) -> list[dict]:
    """Every saved search in the folder, oldest first (the file names are times)."""
    runs = []
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def found(run: dict) -> str:
    """Compare the culprit with the seeded fault.

    yes:             it named the fault, or a part of it
    wrong:           it named a change that is not part of the fault
    no:              it named nothing, but the fault alone fails
    nothing to find: it named nothing, and the fault alone does not fail either
    """
    culprit = run["result"]["culprit"]
    if not culprit:
        return "no" if run["fault_alone"]["verdict"] == "fail" else "nothing to find"
    return "yes" if set(culprit) <= set(run["fault_changes"]) else "wrong"


def seeded(runs: list[dict]) -> list[dict]:
    return [r for r in runs if r.get("fault")]


def false_blames(runs: list[dict]) -> tuple[int, int]:
    """Searches of a lock against itself: how many ended in a fail, and how many there were."""
    # a search with changes but no --fault is only a try, so it doesn't count
    no_change = [r for r in runs if not r.get("fault") and not r["changes"]]
    return sum(1 for r in no_change if r["result"]["status"] == "culprit"), len(no_change)


def wrong_culprits(runs: list[dict]) -> tuple[int, int]:
    """Seeded searches that named a culprit: how many were wrong, and how many there were."""
    named = [r for r in seeded(runs) if r["result"]["culprit"]]
    return sum(1 for r in named if found(r) == "wrong"), len(named)


def rate(k: int, n: int, what: str) -> str:
    """0 of 20 does not mean 0%, so also say how high the true rate can be."""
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
