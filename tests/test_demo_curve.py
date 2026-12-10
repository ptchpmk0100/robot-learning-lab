import json
from pathlib import Path


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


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
