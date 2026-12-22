import pytest

from lockblame.stats import (
    discordant, latency_verdict, mcnemar_p, most_flips, noise_band, upper_bound, verdict,
)


def test_discordant():
    good = [True, True, True, False, False]
    bad = [True, False, False, False, True]
    assert discordant(good, bad) == (2, 1)


def test_discordant_needs_the_same_messages():
    with pytest.raises(ValueError):
        discordant([True, True], [True])


def test_mcnemar():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 0) == 1 / 32
    assert abs(mcnemar_p(3, 1) - 5 / 16) < 1e-12
    assert abs(mcnemar_p(9, 1) - 11 / 1024) < 1e-12
    assert mcnemar_p(0, 5) == 1.0


def test_verdict():
    same = [True] * 190 + [False] * 10
    assert verdict(same, same, band=2) == "pass"
    worse = [True] * 170 + [False] * 30
    assert verdict(same, worse, band=2) == "fail"
    slightly = [True] * 188 + [False] * 12
    assert verdict(same, slightly, band=2) == "within noise"
    better = [True] * 195 + [False] * 5
    assert verdict(same, better, band=2) == "pass"


def test_verdict_needs_a_small_p_value_too():
    # the gap of 3 is above the band, but 6 of 9 happens by chance about 1 time in 4
    good = [True] * 6 + [False] * 3 + [True] * 191
    bad = [False] * 6 + [True] * 3 + [True] * 191
    assert discordant(good, bad) == (6, 3)
    assert verdict(good, bad, band=2) == "within noise"


def test_noise_band_needs_two_runs():
    assert noise_band([]) == 0
    assert noise_band([[True, False, True]]) == 0


def test_noise_band_of_identical_runs_is_zero():
    run = [True, False, True, True]
    assert noise_band([run, list(run), list(run)]) == 0


def test_noise_band_is_the_largest_net_change():
    a = [True, True, True, True]
    b = [True, True, False, False]
    c = [False, True, True, True]
    assert noise_band([a, b, c]) == 2


def test_flips_that_cancel_out_do_not_widen_the_band():
    a = [True, True, False, False]
    b = [False, False, True, True]
    assert noise_band([a, b]) == 0
    assert most_flips([a, b]) == 4
    assert most_flips([a]) == 0


def test_latency_verdict():
    assert latency_verdict(0.30, 0.29, 0.30) == "pass"
    assert latency_verdict(0.30, 0.40, 0.31) == "fail"
    # under the 10% margin
    assert latency_verdict(0.30, 0.32, 0.30) == "within noise"
    # the good lock drifted more
    assert latency_verdict(0.30, 0.45, 0.38) == "within noise"


def test_upper_bound():
    assert abs(upper_bound(0, 20) - 0.139) < 0.001
    assert upper_bound(1, 20) > upper_bound(0, 20) > upper_bound(0, 60)
    assert upper_bound(0, 0) == 1.0
