from lockblame.sim import detect_rate, typical_band

# few trials, to keep the tests fast
TRIALS = 300


def test_same_seed_same_answer():
    assert detect_rate(200, 0.04, trials=50, seed=7) == detect_rate(200, 0.04, trials=50, seed=7)


def test_no_drop_rarely_fails():
    assert detect_rate(200, 0.0, trials=TRIALS) < 0.05


def test_big_drop_almost_always_fails():
    assert detect_rate(200, 0.10, trials=TRIALS) > 0.95


def test_more_messages_see_smaller_drops():
    small, big = typical_band(200, trials=50), typical_band(800, trials=50)
    assert small < big
    assert (detect_rate(800, 0.02, band=big, trials=TRIALS)
            > detect_rate(200, 0.02, band=small, trials=TRIALS))


def test_a_wider_band_hides_small_drops():
    assert detect_rate(200, 0.02, band=8, trials=TRIALS) < detect_rate(200, 0.02, band=2, trials=TRIALS)
