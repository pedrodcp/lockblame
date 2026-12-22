"""Simulate how small a drop verdict() can catch. Run with: python -m lockblame.sim"""
from __future__ import annotations

import random
from statistics import median_high

from lockblame.stats import noise_band, verdict


def detect_rate(
    n: int,
    drop: float,
    base_acc: float = 0.965,
    flip: float = 0.01,
    band: int = 2,
    trials: int = 4000,
    seed: int = 0,
) -> float:
    """Share of trials where verdict() says "fail".

    n:        eval messages
    drop:     the real accuracy drop of the bad lock, 0.02 means 2 points
    base_acc: true accuracy of the good lock
    flip:     chance that noise flips one answer
    band:     the noise band given to verdict()
    """
    rnd = random.Random(seed)
    # only right answers can go wrong
    lose = drop / base_acc
    fails = 0
    for _ in range(trials):
        good_true = [rnd.random() < base_acc for _ in range(n)]
        bad_true = [ok and rnd.random() >= lose for ok in good_true]
        good = [ok != (rnd.random() < flip) for ok in good_true]
        bad = [ok != (rnd.random() < flip) for ok in bad_true]
        if verdict(good, bad, band) == "fail":
            fails += 1
    return fails / trials


def typical_band(n: int, base_acc: float = 0.965, flip: float = 0.01, runs: int = 5,
                 trials: int = 200, seed: int = 0) -> int:
    """The noise band you would usually measure with this many messages and runs."""
    rnd = random.Random(seed)
    bands = []
    for _ in range(trials):
        true = [rnd.random() < base_acc for _ in range(n)]
        bands.append(noise_band([[ok != (rnd.random() < flip) for ok in true]
                                 for _ in range(runs)]))
    return median_high(bands)


SIZES = (200, 400, 800)
DROPS = (0.0, 0.02, 0.04, 0.06, 0.10)


def main() -> None:
    print("messages  band " + "".join(f"{d * 100:>7.0f} pts" for d in DROPS))
    for n in SIZES:
        band = typical_band(n)
        cells = "".join(f"{detect_rate(n, d, band=band) * 100:>10.1f}%" for d in DROPS)
        print(f"{n:>8} {band:>5} {cells}")


if __name__ == "__main__":
    main()
