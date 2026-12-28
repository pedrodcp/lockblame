"""Find the smallest set of changes that causes a regression."""
from __future__ import annotations

from dataclasses import dataclass, field

from lockblame.lock import changes as lock_changes
from lockblame.lock import is_restart, lock_hash, mix
from lockblame.stats import discordant, verdict


def ddmin(changes, fails, parts=None):
    """The smallest list of changes for which fails() is still true (delta debugging).

    fails(all changes) must be true and fails([]) must be false. ddmin asks neither.
    parts is the first split to try, if given.
    """
    changes = list(changes)
    seen = {}

    def test(subset):
        # a frozenset, because the same changes in another order are the same question
        key = frozenset(subset)
        if key not in seen:
            seen[key] = fails(list(subset))
        return seen[key]

    first = [list(p) for p in parts if p] if parts else None
    n = 2
    while len(changes) >= 2:
        size = len(changes)
        if first and len(first) >= 2:
            split, n = first, len(first)
        else:
            split = [changes[i * size // n:(i + 1) * size // n] for i in range(n)]
        first = None

        # is one part enough to fail?
        for part in split:
            if test(part):
                changes, n = part, 2
                break
        else:
            # can one part be dropped?
            for part in split:
                rest = [c for c in changes if c not in part]
                if test(rest):
                    changes, n = rest, max(n - 1, 2)
                    break
            else:
                if n >= size:
                    break  # every change left is needed
                n = min(size, 2 * n)
    return changes


@dataclass
class Result:
    status: str  # "culprit", "no regression" or "eval sets differ"
    culprit: list[str] = field(default_factory=list)
    alone: dict[str, str] = field(default_factory=dict)  # verdict of each culprit change alone
    cleared: list[str] = field(default_factory=list)  # was in a mixed lock that did not fail
    not_tested: list[str] = field(default_factory=list)  # never in a mixed lock that did not fail
    probes: list[dict] = field(default_factory=list)  # in the order they ran


def find(good, bad, prober, band, alpha=0.05, by_cost=False) -> Result:
    """Search the changes between two locks. Every mixed lock is compared with the good lock."""
    names = lock_changes(good, bad)
    if good.get("eval_set") != bad.get("eval_set"):
        # verdict() pairs the same messages, so different messages can't be compared
        return Result("eval sets differ", not_tested=names)

    reference = prober.run(good, 0)
    probes = [{"changes": [], "verdict": "reference", "b": 0, "c": 0,
               "accuracy": reference.accuracy()}]
    answers = {}

    def probe(subset):
        key = frozenset(subset)
        if key not in answers:
            lock = mix(good, bad, sorted(key))
            # with nothing changed, repeat 0 would only read the good lock's answers from the cache
            repeat = 1 if lock_hash(lock) == lock_hash(good) else 0
            result = prober.run(lock, repeat)
            b, c = discordant(reference.outcomes, result.outcomes)
            answers[key] = verdict(reference.outcomes, result.outcomes, band, alpha)
            probes.append({"changes": [n for n in names if n in key],
                           "verdict": answers[key], "b": b, "c": c,
                           "accuracy": result.accuracy()})
        return answers[key]

    # ddmin would blame something even if the bad lock is fine, so check that first
    if probe(names) != "fail":
        return Result("no regression", not_tested=names, probes=probes)

    parts = None
    if by_cost:
        cheap = [n for n in names if not is_restart(n)]
        restart = [n for n in names if is_restart(n)]
        names, parts = cheap + restart, [cheap, restart]

    culprit = ddmin(names, lambda subset: probe(subset) == "fail", parts)
    alone = {name: probe([name]) for name in culprit}

    passed = set()
    for p in probes:
        if p["verdict"] in ("pass", "within noise"):
            passed.update(p["changes"])
    others = [n for n in names if n not in culprit]
    return Result(
        "culprit",
        culprit=culprit,
        alone=alone,
        cleared=[n for n in others if n in passed],
        not_tested=[n for n in others if n not in passed],
        probes=probes,
    )
