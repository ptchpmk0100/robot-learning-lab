import importlib.util
import json
import os
from pathlib import Path

import pytest


def _module():
    path = Path(__file__).parents[1] / "tools/check_videos.py"
    spec = importlib.util.spec_from_file_location("check_videos", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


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


def _fixture(tmp_path: Path, monkeypatch) -> Path:
    harness = tmp_path / "harness"
    policy = "lerobot:/checkpoint"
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
                    "sentence": "Pick up.",
                    "scene": "standard",
                    "n": 100,
                    "successes": 99,
                    "failed_seeds": [40001],
                    "latency_ms": {"p50": 1.0, "p95": 2.0, "calls": 10},
                }
            ],
            "null_checks": [{"task": "lift", "scene": "standard", "n": 100, "do_nothing": 0, "random": 0}],
            "null_problems": [],
            "passed": True,
        },
    )
    manifest_dir = tmp_path / "video-run"
    (manifest_dir / "clip.mp4").parent.mkdir(parents=True)
    (manifest_dir / "clip.mp4").write_bytes(b"video")
    manifest = manifest_dir / "manifest.json"
    _write(
        manifest,
        {
            "harness": "../harness",
            "clips": [
                {"file": "clip.mp4", "policy": policy, "task": "lift", "seed": 40001, "label": "failure"}
            ],
        },
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ffprobe = bin_dir / "ffprobe"
    ffprobe.write_text("#!/bin/sh\nprintf '2.500000\\n'\n")
    ffprobe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return manifest


def test_matching_label_existing_clip_and_positive_duration_pass(tmp_path, monkeypatch, capsys):
    module = _module()
    manifest = _fixture(tmp_path, monkeypatch)
    assert module.main([str(manifest)]) == 0
    assert capsys.readouterr().out == "PASS: 1 video label matches simulator state and every clip has positive duration\n"


def test_label_mismatch_fails_loudly(tmp_path, monkeypatch, capsys):
    module = _module()
    manifest = _fixture(tmp_path, monkeypatch)
    data = json.loads(manifest.read_text())
    data["clips"][0]["label"] = "success"
    _write(manifest, data)
    assert module.main([str(manifest)]) == 1
    assert "label is success; harness result is failure" in capsys.readouterr().out


def test_missing_clip_or_zero_duration_fails(tmp_path, monkeypatch, capsys):
    module = _module()
    manifest = _fixture(tmp_path, monkeypatch)
    (manifest.parent / "clip.mp4").unlink()
    assert module.main([str(manifest)]) == 1
    assert "clip file is missing" in capsys.readouterr().out

    manifest = _fixture(tmp_path / "zero", monkeypatch)
    ffprobe = tmp_path / "zero/bin/ffprobe"
    ffprobe.write_text("#!/bin/sh\nprintf '0.000000\\n'\n")
    ffprobe.chmod(0o755)
    assert module.main([str(manifest)]) == 1
    assert "zero duration" in capsys.readouterr().out


def test_malformed_manifest_fails_without_traceback(tmp_path, capsys):
    module = _module()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{")
    assert module.main([str(manifest)]) == 1
    captured = capsys.readouterr()
    assert captured.out.startswith("FAIL: ")
    assert "Traceback" not in captured.out + captured.err


def test_malformed_compared_harness_fails_loudly(tmp_path, monkeypatch, capsys):
    module = _module()
    manifest = _fixture(tmp_path, monkeypatch)
    (tmp_path / "harness/result.json").write_text("[")
    assert module.main([str(manifest)]) == 1
    assert capsys.readouterr().out.startswith("FAIL: ")


def _assert_fail(code: int, capsys) -> None:
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out.startswith("FAIL: ")
    assert "Traceback" not in captured.out + captured.err


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task", ["lift"]),
        ("task", {}),
        ("label", {}),
        ("label", ["failure"]),
        ("file", "a" * 5000),
        ("file", "a\ud800"),
    ],
)
def test_wrong_clip_value_fails_loudly(tmp_path, monkeypatch, capsys, field, value):
    module = _module()
    manifest = _fixture(tmp_path, monkeypatch)
    data = json.loads(manifest.read_text())
    data["clips"][0][field] = value
    _write(manifest, data)
    _assert_fail(module.main([str(manifest)]), capsys)


def test_unhashable_null_check_task_in_harness_fails_loudly(tmp_path, monkeypatch, capsys):
    module = _module()
    manifest = _fixture(tmp_path, monkeypatch)
    source = tmp_path / "harness/result.json"
    result = json.loads(source.read_text())
    result["null_checks"][0]["task"] = []
    _write(source, result)
    _assert_fail(module.main([str(manifest)]), capsys)


def test_non_utf8_ffprobe_error_fails_loudly(tmp_path, monkeypatch, capsys):
    module = _module()
    manifest = _fixture(tmp_path, monkeypatch)
    (tmp_path / "bin/ffprobe").write_text("#!/bin/sh\nprintf 'bad \\377 tag\\n' >&2\nexit 1\n")
    _assert_fail(module.main([str(manifest)]), capsys)


@pytest.mark.parametrize("name", ["video-run/manifest.json", "harness/result.json"])
def test_no_wrong_value_in_a_read_file_raises(tmp_path, monkeypatch, capsys, name):
    module = _module()
    manifest = _fixture(tmp_path, monkeypatch)
    _sweep(tmp_path / name, lambda: module.main([str(manifest)]), capsys)


def _absolute_harness_policy(tmp_path: Path, policy: str) -> None:
    result_path = tmp_path / "harness" / "result.json"
    result = json.loads(result_path.read_text())
    result["policies"] = [policy]
    result["cells"][0]["policy"] = policy
    _write(result_path, result)


@pytest.mark.parametrize(
    ("clip_policy", "label", "code"),
    [
        ("lerobot:runs/train/pretrained_model", "failure", 0),
        ("lerobot:runs/train/pretrained_model", "success", 1),
        ("lerobot:runs/other/pretrained_model", "failure", 1),
        ("lerobot-cuda:runs/train/pretrained_model", "failure", 1),
    ],
)
def test_manifest_names_a_checkpoint_from_runs_while_the_harness_recorded_it_absolutely(
    tmp_path, monkeypatch, capsys, clip_policy, label, code
):
    module = _module()
    manifest = _fixture(tmp_path, monkeypatch)
    _absolute_harness_policy(tmp_path, "lerobot:/home/someone/checkout/runs/train/pretrained_model")
    value = json.loads(manifest.read_text())
    value["clips"][0].update({"policy": clip_policy, "label": label})
    _write(manifest, value)

    assert module.main([str(manifest)]) == code
    assert capsys.readouterr().out.startswith("PASS: " if code == 0 else "FAIL: ")
