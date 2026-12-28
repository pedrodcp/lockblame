from copy import deepcopy
from itertools import combinations

from lockblame.lock import is_restart, overlay
from lockblame.probe import CachedProber, FakeProber
from lockblame.search import ddmin, find


def counting(rule):
    calls = []

    def fails(subset):
        calls.append(frozenset(subset))
        return rule(set(subset))

    return fails, calls


def test_single_culprit():
    for culprit in "abcde":
        fails, calls = counting(lambda s, c=culprit: c in s)
        assert ddmin("abcde", fails) == [culprit]
        assert len(calls) == len(set(calls))


def test_interaction():
    for x, y in combinations("abcde", 2):
        fails, calls = counting(lambda s, x=x, y=y: x in s and y in s)
        assert sorted(ddmin("abcde", fails)) == [x, y]
        assert len(calls) == len(set(calls))


def test_every_change_needed():
    fails, _ = counting(lambda s: len(s) == 4)
    assert ddmin("abcd", fails) == list("abcd")


def test_parts_is_the_first_split():
    fails, calls = counting(lambda s: "d" in s)
    assert ddmin("abcde", fails, parts=[["a", "d"], ["b", "c", "e"]]) == ["d"]
    assert calls[0] == frozenset("ad")


GOOD = {
    "base_model": {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "989aa79"},
    "adapter": {"digest": "sha256:a3", "source": "mlflow:banking-intent/v3"},
    "system_prompt": "sha256:p1",
    "chat_template": "sha256:t1",
    "sampling": {"temperature": 0, "max_tokens": 16},
    "engine": {"image": "vllm/vllm-openai:v0.34.0@sha256:i1", "dtype": "half",
               "max_model_len": 4096, "gpu_memory_utilization": 0.45, "max_lora_rank": 16},
    "eval_set": "sha256:e1",
    "hardware": {"gpu": "Tesla T4"},
}

# three cheap changes and two that need a restart
BAD = overlay(GOOD, {
    "adapter": {"digest": "sha256:a4"},
    "system_prompt": "sha256:p2",
    "sampling": {"temperature": 0.7},
    "engine": {"image": "vllm/vllm-openai:v0.35.0@sha256:i2", "gpu_memory_utilization": 0.40},
})


def prober_for(breaks):
    """180 of 200 messages are right. breaks(lock) says how many more go wrong."""
    seen = []

    def rule(lock, repeat):
        seen.append((lock, repeat))
        outcomes = [i % 10 != 0 for i in range(200)]
        for i in range(1, 1 + breaks(lock)):
            outcomes[i] = False
        if repeat:
            # noise: one message gets worse and one gets better
            outcomes[100 + repeat] = not outcomes[100 + repeat]
            outcomes[150] = not outcomes[150]
        return outcomes

    return FakeProber(rule), seen


def new_prompt(lock):
    return 30 if lock["system_prompt"] == "sha256:p2" else 0


def new_adapter_and_hot(lock):
    both = lock["adapter"]["digest"] == "sha256:a4" and lock["sampling"]["temperature"] > 0
    return 30 if both else 0


def test_find_single_culprit():
    prober, _ = prober_for(new_prompt)
    result = find(GOOD, BAD, prober, band=4)
    assert result.status == "culprit"
    assert result.culprit == ["system_prompt"]
    assert result.alone == {"system_prompt": "fail"}
    # every change is in exactly one list
    assert sorted(result.culprit + result.cleared + result.not_tested) == [
        "adapter.digest", "engine.gpu_memory_utilization", "engine.image",
        "sampling.temperature", "system_prompt"]


def test_find_interaction():
    prober, _ = prober_for(new_adapter_and_hot)
    result = find(GOOD, BAD, prober, band=4)
    assert result.status == "culprit"
    assert sorted(result.culprit) == ["adapter.digest", "sampling.temperature"]
    assert result.alone == {"adapter.digest": "pass", "sampling.temperature": "pass"}
    asked = [frozenset(p["changes"]) for p in result.probes]
    assert len(asked) == len(set(asked))


def test_same_lock_is_no_regression(tmp_path):
    prober, seen = prober_for(lambda lock: 0)
    result = find(GOOD, deepcopy(GOOD), CachedProber(prober, str(tmp_path)), band=4)
    assert result.status == "no regression"
    # the second run is a new measurement, not a cache hit
    assert [repeat for _, repeat in seen] == [0, 1]


def test_a_drop_inside_the_noise_blames_nothing():
    prober, _ = prober_for(lambda lock: 3 if lock != GOOD else 0)
    result = find(GOOD, BAD, prober, band=4)
    assert result.status == "no regression"
    assert result.probes[-1]["verdict"] == "within noise"
    assert result.culprit == []


def test_different_eval_sets_are_refused():
    prober, seen = prober_for(lambda lock: 0)
    result = find(GOOD, overlay(GOOD, {"eval_set": "sha256:e2"}), prober, band=4)
    assert result.status == "eval sets differ"
    assert seen == []


def test_a_second_culprit_is_not_cleared():
    bad = overlay(GOOD, {"adapter": {"digest": "sha256:a4"}, "system_prompt": "sha256:p2",
                         "sampling": {"temperature": 0.7}})
    prober, _ = prober_for(
        lambda lock: 30 if lock["adapter"]["digest"] == "sha256:a4" else new_prompt(lock))
    result = find(GOOD, bad, prober, band=4)
    assert result.culprit == ["adapter.digest"]
    assert "system_prompt" in result.not_tested
    assert "system_prompt" not in result.cleared


def test_by_cost_avoids_the_restart_changes():
    def restarts_asked(result):
        # skip the good lock and the full bad lock
        return [c for p in result.probes[2:] for c in p["changes"] if is_restart(c)]

    prober, _ = prober_for(new_prompt)
    assert restarts_asked(find(GOOD, BAD, prober, band=4))

    prober, _ = prober_for(new_prompt)
    result = find(GOOD, BAD, prober, band=4, by_cost=True)
    assert result.culprit == ["system_prompt"]
    assert restarts_asked(result) == []
