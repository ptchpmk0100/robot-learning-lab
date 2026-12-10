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


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    train = tmp_path / "lora-run"
    checkpoint = train / "lora_100-train/checkpoints/002000/pretrained_model"
    checkpoint.mkdir(parents=True)
    _write(
        train / "lora_100.json",
        {
            "name": "lora_100",
            "config": "lora",
            "demos_per_task": 100,
            "episodes": list(range(200)),
            "learnable_params": 742656,
            "peak_vram_gb": 3.1,
            "step_s": 3.25,
            "checkpoint": "lora_100-train/checkpoints/002000/pretrained_model",
            "command": ["--policy.use_peft=true", "--peft.r=16"],
        },
    )
    policy = f"lerobot-cuda:{checkpoint}"
    harness = tmp_path / "smol-policy-harness"
    cells = []
    for task, successes in (("lift", 1), ("place", 0)):
        cells.append(
            {
                "policy": policy,
                "task": task,
                "paraphrase": 0,
                "sentence": task,
                "scene": "standard",
                "n": 100,
                "successes": successes,
                "failed_seeds": list(range(40000 + successes, 40100)),
                "latency_ms": {"p50": 1.0, "p95": 2.0, "calls": 10},
            }
        )
    _write(
        harness / "result.json",
        {
            "seed_block": "dev",
            "seeds": [40000, 40099],
            "n": 100,
            "policies": [policy],
            "cells": cells,
            "null_checks": [
                {"task": task, "scene": "standard", "n": 100, "do_nothing": 0, "random": 0}
                for task in ("lift", "place")
            ],
            "null_problems": [],
            "passed": True,
        },
    )
    return train, harness


def test_table_lists_measured_and_missing_configurations(tmp_path, capsys):
    from rll import param_study

    train, harness = _fixture(tmp_path)
    assert param_study.main(["table", str(train), str(harness)]) == 1
    output = capsys.readouterr().out
    assert "| LoRA rank 16 | lift 1/100; place 0/100 | 742656 | 3.10 GB | 3.250 s |" in output
    assert "| frozen | missing | missing | missing | missing |" in output
    assert "| full | missing | missing | missing | missing |" in output
    assert output.rstrip().endswith("FAIL: 2 planned configurations are missing")


def test_malformed_training_file_fails_without_traceback(tmp_path, capsys):
    from rll import param_study

    train, harness = _fixture(tmp_path)
    (train / "lora_100.json").write_text("{")
    assert param_study.main(["table", str(train), str(harness)]) == 1
    captured = capsys.readouterr()
    assert captured.out.startswith("FAIL: ")
    assert "Traceback" not in captured.out + captured.err


def test_malformed_compared_harness_file_fails_loudly(tmp_path, capsys):
    from rll import param_study

    train, harness = _fixture(tmp_path)
    (harness / "result.json").write_text("[")
    assert param_study.main(["table", str(train), str(harness)]) == 1
    assert capsys.readouterr().out.startswith("FAIL: ")


def test_empty_measurement_cell_fails_loudly(tmp_path, capsys):
    from rll import param_study

    train, harness = _fixture(tmp_path)
    row = json.loads((train / "lora_100.json").read_text())
    row["peak_vram_gb"] = None
    _write(train / "lora_100.json", row)
    assert param_study.main(["table", str(train), str(harness)]) == 1
    assert "peak_vram_gb" in capsys.readouterr().out


@pytest.mark.parametrize("config", [["lora"], {}])
def test_unhashable_config_fails_loudly(tmp_path, capsys, config):
    from rll import param_study

    train, harness = _fixture(tmp_path)
    _write(train / "other.json", {"config": config})
    # Skipped like any other unplanned config (RL results keep an object there); the table is still built.
    assert param_study.main(["table", str(train), str(harness)]) == 1
    assert capsys.readouterr().out.rstrip().endswith("FAIL: 2 planned configurations are missing")


@pytest.mark.parametrize(
    "log",
    [b"", b"\xff\xfe\x00", b"step_s:abc mem_gb:3.1\n", b"step_s:3.25\n", b"step_s:nan mem_gb:3.1\n"],
)
def test_malformed_compared_log_fails_loudly(tmp_path, capsys, log):
    from rll import param_study

    train, harness = _fixture(tmp_path)
    (train / "lora_100.log").write_bytes(log)
    assert param_study.main(["table", str(train), str(harness)]) == 1
    captured = capsys.readouterr()
    assert captured.out.startswith("FAIL: ")
    assert "lora_100.log" in captured.out
    assert "Traceback" not in captured.out + captured.err


@pytest.mark.parametrize("field", ["learnable_params", "peak_vram_gb", "step_s"])
def test_number_too_large_for_a_float_fails_loudly(tmp_path, capsys, field):
    from rll import param_study

    train, harness = _fixture(tmp_path)
    row = json.loads((train / "lora_100.json").read_text())
    row[field] = 10**400
    _write(train / "lora_100.json", row)
    code = param_study.main(["table", str(train), str(harness)])
    output = capsys.readouterr().out
    assert code == 1
    assert output.startswith("FAIL: ")


@pytest.mark.parametrize("name", ["lora-run/lora_100.json", "smol-policy-harness/result.json"])
def test_no_wrong_value_in_a_read_file_raises(tmp_path, capsys, name):
    from rll import param_study

    train, harness = _fixture(tmp_path)
    _sweep(tmp_path / name, lambda: param_study.main(["table", str(train), str(harness)]), capsys)
