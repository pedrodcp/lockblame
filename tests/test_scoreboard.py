import json

from lockblame.scoreboard import false_blames, found, load_runs, render, wrong_culprits


def seeded(culprit, fault_changes=("adapter.digest",), alone="fail", **more):
    return {
        "fault": "noisy-labels-50", "fault_changes": list(fault_changes),
        "fault_alone": {"accuracy_good": 0.965, "accuracy": 0.87, "b": 21, "c": 2, "verdict": alone},
        "changes": ["adapter.digest", "engine.dtype", "sampling.temperature"],
        "eval_size": 200, "restarts": 1, "seconds": 600.0,
        "result": {"status": "culprit" if culprit else "no regression", "culprit": culprit,
                   "probes": [{}] * 4},
        **more,
    }


def unseeded(status, changes=(), culprit=()):
    return {
        "fault": None, "fault_changes": [], "fault_alone": None, "changes": list(changes),
        "eval_size": 200, "restarts": 0, "seconds": 120.0,
        "result": {"status": status, "culprit": list(culprit), "probes": [{}] * 2},
    }


def test_found():
    assert found(seeded(["adapter.digest"])) == "yes"
    assert found(seeded(["engine.dtype"])) == "wrong"
    assert found(seeded(["adapter.digest", "engine.dtype"])) == "wrong"
    assert found(seeded([])) == "no"
    assert found(seeded([], alone="within noise")) == "nothing to find"
    # a fault of two changes, and only one of them matters
    assert found(seeded(["adapter.digest"], ["adapter.digest", "sampling.temperature"])) == "yes"


def test_false_blames_count_only_searches_without_changes():
    runs = [
        unseeded("no regression"),
        unseeded("culprit"),  # the same lock twice, and still a fail
        unseeded("culprit", ["engine.dtype"], ["engine.dtype"]),
        seeded(["engine.dtype"]),
    ]
    assert false_blames(runs) == (1, 2)


def test_wrong_culprits_count_only_seeded_searches_that_named_one():
    runs = [seeded(["adapter.digest"]), seeded(["engine.dtype"]), seeded([]), unseeded("culprit")]
    assert wrong_culprits(runs) == (1, 2)


def test_the_table_from_saved_files(tmp_path):
    (tmp_path / "2026-12-21T10-02.json").write_text(json.dumps(unseeded("no regression")))
    (tmp_path / "2026-12-21T10-01.json").write_text(json.dumps(seeded([], fault="second")))
    (tmp_path / "2026-12-21T10-00.json").write_text(json.dumps(seeded(["adapter.digest"])))
    (tmp_path / "try").mkdir()  # searches in a subfolder are not counted
    (tmp_path / "try" / "2026-12-21T09-00.json").write_text(json.dumps(unseeded("culprit")))
    assert render(load_runs(str(tmp_path))).splitlines() == [
        "| Seeded fault | Drop it causes alone | Found | Probes | Restarts | Minutes |",
        "|---|---|---|---|---|---|",
        "| noisy-labels-50 | 9.5 points (21 worse, 2 better) | yes | 4 | 1 | 10.0 |",
        "| second | 9.5 points (21 worse, 2 better) | no | 4 | 1 | 10.0 |",
        "",
        "False blames: 0 in 1 no-change runs (the true rate can be up to 95%).",
        "",
        "Wrong culprits: 0 in 1 searches that named a culprit (the true rate can be up to 95%).",
        "",
        "Eval set: 200 messages.",
    ]
