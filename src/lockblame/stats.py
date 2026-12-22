"""Decide if the bad lock is really worse, or if it's just noise."""
from __future__ import annotations

from itertools import combinations
from math import comb


def discordant(good: list[bool], bad: list[bool]) -> tuple[int, int]:
    """How many messages got worse (b) and how many got better (c)."""
    if len(good) != len(bad):
        raise ValueError(f"probes have different lengths: {len(good)} and {len(bad)}")
    b = sum(1 for g, x in zip(good, bad) if g and not x)
    c = sum(1 for g, x in zip(good, bad) if x and not g)
    return b, c


def mcnemar_p(b: int, c: int) -> float:
    """The chance of b or more "worse" in b + c fair coin tosses."""
    n = b + c
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n


def noise_band(runs: list[list[bool]]) -> int:
    """The largest net change between any two runs of the same lock."""
    band = 0
    for one, two in combinations(runs, 2):
        b, c = discordant(one, two)
        band = max(band, abs(b - c))
    return band


def most_flips(runs: list[list[bool]]) -> int:
    """The most messages that differ between any two runs, in both directions."""
    return max((sum(discordant(one, two)) for one, two in combinations(runs, 2)), default=0)


def verdict(good: list[bool], bad: list[bool], band: int, alpha: float = 0.05) -> str:
    b, c = discordant(good, bad)
    if b <= c:
        return "pass"
    if b - c > band and mcnemar_p(b, c) < alpha:
        return "fail"
    return "within noise"


def latency_verdict(before: float, bad: float, after: float, margin: float = 0.10) -> str:
    """Compare p95. before and after are the good lock, measured on both sides of the bad one."""
    slow, drift = max(before, after), abs(before - after)
    if bad <= slow:
        return "pass"
    if bad - slow > drift and bad > slow * (1 + margin):
        return "fail"
    return "within noise"


def upper_bound(k: int, n: int, confidence: float = 0.95) -> float:
    """Seen k times in n runs: the highest true rate that still fits."""
    if n == 0 or k >= n:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(50):
        p = (low + high) / 2
        if sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1)) > 1 - confidence:
            low = p
        else:
            high = p
    return high
