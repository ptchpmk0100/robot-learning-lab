import json
from pathlib import Path

import pytest


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


# Wrong types and unusable values; 10**400 overflows before anything is allocated.
WRONG = (None, True, -1, 1.5, 10**400, "", "x", "a\x00b", "a\ud800", "a" * 5000, [], ["x"], [[]], {}, {"x": []})


def _mutations(value):
    """Every copy of a JSON document with exactly one node replaced by a wrong value."""
    yield from WRONG
    if isinstance(value, dict):
        for key, child in value.items():
            for changed in _mutations(child):
                yield {**value, key: changed}
    elif isinstance(value, list) and value:
        for changed in _mutations(value[0]):
            yield [changed, *value[1:]]


def _sweep(path: Path, run, capsys) -> None:
    original = json.loads(path.read_text())
    for changed in _mutations(original):
        _write(path, changed)
        code = run()
        output = capsys.readouterr().out
        assert code == 0 or (code == 1 and any(line.startswith("FAIL: ") for line in output.splitlines()))
    _write(path, original)


def _fixture(tmp_path: Path) -> Path:
    train = tmp_path / "runs" / "act-train"
    checkpoint = train / "lift_act_25-train/checkpoints/020000/pretrained_model"
    checkpoint.mkdir(parents=True)
    _write(
        train / "lift_act_25.json",
        {
            "task": "lift",
            "policy": "act",
            "demos": 25,
            "episodes": list(range(25)),
            "checkpoint": "lift_act_25-train/checkpoints/020000/pretrained_model",
        },
    )
    harness = tmp_path / "runs" / "score-policy-harness"
    policy = f"lerobot:{checkpoint}"
    failed = list(range(40036, 40100))
    _write(
        harness / "result.json",
        {
            "seed_block": "dev",
            "seeds": [40000, 40099],
            "n": 100,
            "policies": [policy],
            "cells": [
                {
                    "policy": policy,
                    "task": "lift",
                    "paraphrase": 0,
                    "sentence": "Pick up the cube.",
                    "scene": "standard",
                    "n": 100,
                    "successes": 36,
                    "failed_seeds": failed,
                    "latency_ms": {"p50": 2.0, "p95": 3.0, "calls": 10},
                }
            ],
            "null_checks": [
                {"task": "lift", "scene": "standard", "n": 100, "do_nothing": 0, "random": 1}
            ],
            "null_problems": [],
            "passed": True,
        },
    )
    return harness


def test_table_reads_demo_count_and_checkpoint_from_training_run(tmp_path, capsys):
    from rll import demo_curve

    harness = _fixture(tmp_path)
    assert demo_curve.main(["table", str(harness)]) == 0
    output = capsys.readouterr().out
    assert "| ACT | lift | 25 | 36/100 |" in output
    assert harness.name in output
    assert "lift_act_25-train/checkpoints/020000/pretrained_model" in output
    assert "NOTE: demo count, policy, and checkpoint come from lift_act_25.json" in output


def test_missing_named_harness_fails_loudly(tmp_path, capsys):
    from rll import demo_curve

    assert demo_curve.main(["table", str(tmp_path / "missing")]) == 1
    assert capsys.readouterr().out.startswith("FAIL: ")


def test_malformed_harness_result_fails_without_traceback(tmp_path, capsys):
    from rll import demo_curve

    harness = tmp_path / "bad-policy-harness"
    harness.mkdir()
    (harness / "result.json").write_text("{")
    assert demo_curve.main(["table", str(harness)]) == 1
    captured = capsys.readouterr()
    assert captured.out.startswith("FAIL: ")
    assert "Traceback" not in captured.out + captured.err


def test_malformed_compared_training_result_fails_loudly(tmp_path, capsys):
    from rll import demo_curve

    harness = _fixture(tmp_path)
    train_json = tmp_path / "runs/act-train/lift_act_25.json"
    train_json.write_text("{")
    assert demo_curve.main(["table", str(harness)]) == 1
    assert capsys.readouterr().out.startswith("FAIL: ")


def test_wrong_seed_set_or_failed_null_check_fails(tmp_path, capsys):
    from rll import demo_curve

    harness = _fixture(tmp_path)
    result = json.loads((harness / "result.json").read_text())
    result["seeds"] = [40000, 40098]
    _write(harness / "result.json", result)
    assert demo_curve.main(["table", str(harness)]) == 1
    assert "40000-40099" in capsys.readouterr().out

    harness = _fixture(tmp_path / "second")
    result = json.loads((harness / "result.json").read_text())
    result["null_checks"][0]["random"] = 3
    _write(harness / "result.json", result)
    assert demo_curve.main(["table", str(harness)]) == 1
    assert "null" in capsys.readouterr().out.lower()


def _assert_fail(code: int, capsys) -> None:
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out.startswith("FAIL: ")
    assert "Traceback" not in captured.out + captured.err


@pytest.mark.parametrize("task", [[], {}])
def test_unhashable_null_check_task_fails_loudly(tmp_path, capsys, task):
    from rll import demo_curve

    harness = _fixture(tmp_path)
    result = json.loads((harness / "result.json").read_text())
    result["null_checks"][0]["task"] = task
    _write(harness / "result.json", result)
    _assert_fail(demo_curve.main(["table", str(harness)]), capsys)


@pytest.mark.parametrize(
    ("field", "value"),
    [("policy", ["act"]), ("policy", {}), ("demos", 10**30)],
)
def test_wrong_training_value_fails_loudly(tmp_path, capsys, field, value):
    from rll import demo_curve

    harness = _fixture(tmp_path)
    train_json = tmp_path / "runs/act-train/lift_act_25.json"
    row = json.loads(train_json.read_text())
    row[field] = value
    _write(train_json, row)
    _assert_fail(demo_curve.main(["table", str(harness)]), capsys)


def test_latency_too_large_for_a_float_fails_loudly(tmp_path, capsys):
    from rll import demo_curve

    harness = _fixture(tmp_path)
    result = json.loads((harness / "result.json").read_text())
    result["cells"][0]["latency_ms"]["p95"] = 10**400
    _write(harness / "result.json", result)
    _assert_fail(demo_curve.main(["table", str(harness)]), capsys)


def test_over_long_checkpoint_path_fails_loudly(tmp_path, capsys):
    from rll import demo_curve

    harness = _fixture(tmp_path)
    result = json.loads((harness / "result.json").read_text())
    policy = "lerobot:/" + "a" * 5000 + "/b/c/d/pretrained_model"
    result["policies"] = [policy]
    result["cells"][0]["policy"] = policy
    _write(harness / "result.json", result)
    _assert_fail(demo_curve.main(["table", str(harness)]), capsys)


@pytest.mark.parametrize("name", ["runs/score-policy-harness/result.json", "runs/act-train/lift_act_25.json"])
def test_no_wrong_value_in_a_read_file_raises(tmp_path, capsys, name):
    from rll import demo_curve

    harness = _fixture(tmp_path)
    _sweep(tmp_path / name, lambda: demo_curve.main(["table", str(harness)]), capsys)


def test_a_run_with_an_execution_option_is_not_a_point_of_the_demo_curve(tmp_path, capsys):
    from rll import demo_curve

    harness = _fixture(tmp_path)
    data = json.loads((harness / "result.json").read_text())
    data.update(execution={"n_action_steps": 20}, command=["score", "--n-action-steps", "20"])
    _write(harness / "result.json", data)
    assert demo_curve.main(["table", str(harness)]) == 1
    assert "execution" in capsys.readouterr().out
