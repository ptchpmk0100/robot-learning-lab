import json
from pathlib import Path


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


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
