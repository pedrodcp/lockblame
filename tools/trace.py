"""Print every question the culprit search asks, and how many it needs.

    python tools/trace.py

No locks and no GPU: a set of changes "fails" when it holds the whole culprit.
"""
from itertools import combinations

from lockblame.search import ddmin

FIVE = ["adapter", "system prompt", "temperature", "image", "GPU memory"]
CHEAP, RESTART = FIVE[:3], FIVE[3:]


def trace(changes, culprit, parts=None):
    asked = []

    def fails(subset):
        failed = set(culprit) <= set(subset)
        asked.append((subset, failed))
        return failed

    return ddmin(changes, fails, parts), asked


def show(changes, culprit, parts=None):
    result, asked = trace(changes, culprit, parts)
    width = max(4, *(len(c) for c in changes))
    print("probe  " + "  ".join(c.ljust(width) for c in changes) + "  verdict")
    for i, (subset, failed) in enumerate(asked, 1):
        row = "  ".join(("bad" if c in subset else "good").ljust(width) for c in changes)
        print(f"{i:>5}  {row}  {'fail' if failed else 'pass'}")
    print(f"culprit: {', '.join(result)} after {len(asked)} probes\n")


def costs(changes):
    one = [len(trace(changes, [c])[1]) for c in changes]
    two = [len(trace(changes, pair)[1]) for pair in combinations(changes, 2)]
    print(f"{len(changes)} changes, one culprit at each position: probes {one}")
    print(f"{len(changes)} changes, every pair of culprits: probes {two}\n")


if __name__ == "__main__":
    show(FIVE, ["adapter", "temperature"])
    show(list("abcd"), ["b", "d"])
    costs(FIVE)
    print("cheap changes first:")
    show(FIVE, ["system prompt"], [CHEAP, RESTART])
    show(FIVE, ["temperature", "image"], [CHEAP, RESTART])
