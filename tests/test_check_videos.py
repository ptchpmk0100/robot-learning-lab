import importlib.util
import json
import os
from pathlib import Path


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
