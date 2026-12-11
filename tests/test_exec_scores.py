"""P5-04: the exec_scores command: execution modes x delays x scenes on development v2 seeds, null checks per scene, and
bar P5-b (naive async at 0 ms gives PolicyV2(execute=s)'s commands at every step of every seed) in the exit code."""
import json

import numpy as np
import pytest
from teleop_il.policy_v2 import CHUNK, PolicyV2

import rll.exec_scores as es
from rll.exec_scores import main
from rll.seeds import DEV_V2

FEW = DEV_V2[:2]


def chunks(x):
    x = np.asarray(x, float)
    out = np.zeros((x.shape[0], CHUNK, 4))
    out[:, :, :3] = 0.02 * np.tanh(x[:, None, :3]) * np.arange(1, CHUNK + 1)[None, :, None]
    out[:, :, 3] = np.where(np.abs(x[:, None, 0]) < 0.05, 5.0, -5.0)
    return out


def fake_loader(path, beta):
    return chunks, 0.01


def run(tmp_path, *extra, loader=fake_loader, levels=(0, 100), **kwargs):
    argv = ["--runs-dir", str(tmp_path), "--policy", "some/policy", "--scene", "standard", *extra]
    code = main(argv, seeds=FEW, levels_ms=levels, chunk_loader=loader, **kwargs)
    return code, sorted(p for p in tmp_path.iterdir() if p.is_dir()) if tmp_path.exists() else []


def test_every_mode_and_delay_is_scored_per_scene_and_written_to_a_new_folder(tmp_path, capsys):
    code, (folder,) = run(tmp_path, "--scene", "push")
    assert code == 0 and folder.name.endswith("-exec-scores")
    result = json.loads((folder / "result.json").read_text())
    assert result["passed"] is True and result["seeds"] == [FEW[0], FEW[-1]] and result["horizon"] == 10
    assert result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]
    (policy,) = result["policies"]
    assert [s["scene"] for s in policy["scenes"]] == ["standard", "push"]
    for scene in policy["scenes"]:
        assert scene["null_problems"] == [] and scene["async_equals_sync"] is True
        assert [(r["mode"], r["delay_ms"]) for r in scene["rows"]] == [
            (mo, ms) for mo in ("sync", "naive", "ensemble") for ms in (0, 100)]
        assert all(r["n"] == len(FEW) and len(r["per_seed"]) == len(FEW) for r in scene["rows"])
        assert scene["sync_reference"]["n"] == len(FEW)
    table = (folder / "table.txt").read_text()
    assert table in capsys.readouterr().out and "push" in table and "ensemble" in table
    assert len(list((folder / "cells").iterdir())) == 2          # one file per policy and scene, written as each ends


def test_a_naive_async_that_differs_from_sync_at_zero_ms_fails_loudly(tmp_path):
    other = lambda chunk_fn, m, s: PolicyV2(chunk_fn, m=m, execute=s + 1)       # a different horizon: different commands
    code, (folder,) = run(tmp_path, sync_factory=other)
    scene = json.loads((folder / "result.json").read_text())["policies"][0]["scenes"][0]
    assert code == 1 and scene["async_equals_sync"] is False and scene["first_difference"] is not None


def test_a_failing_null_check_makes_the_command_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(es, "null_problems", lambda env, seeds: ["random policy succeeded 2/2"])
    code, (folder,) = run(tmp_path)
    result = json.loads((folder / "result.json").read_text())
    assert code == 1 and result["passed"] is False
    assert result["policies"][0]["scenes"][0]["null_problems"] == ["random policy succeeded 2/2"]


def test_modes_and_horizon_can_be_chosen_and_impossible_settings_fail_before_any_run(tmp_path, capsys):
    code, (folder,) = run(tmp_path, "--mode", "naive", "--horizon", "5")
    scene = json.loads((folder / "result.json").read_text())["policies"][0]["scenes"][0]
    assert code == 0 and [r["mode"] for r in scene["rows"]] == ["naive", "naive"]
    capsys.readouterr()
    for extra, levels in ((("--mode", "naive", "--horizon", "5"), (0, 300)),   # 6 steps: no request in flight at s 5
                          ((), (100,)),                                         # no 0 ms row: P5-b cannot be checked
                          (("--delay-ms", "100", "--delay-ms", "0"), (0,)),     # the 0 ms row must come first
                          (("--delay-ms", "0", "--delay-ms", "75"), (0,))):     # between control steps
        code, folders = run(tmp_path / "x", *extra, levels=levels)
        assert code == 1 and not folders and "FAIL" in capsys.readouterr().out

def test_the_default_levels_and_seeds():
    assert es.LEVELS_MS == (0, 50, 100, 150, 200, 250, 300) and es.DEV_V2 == tuple(range(40_000, 40_100))


@pytest.mark.parametrize("make", [
    lambda d: None,                                                          # no run.json, no policy.onnx
    lambda d: (d / "run.json").write_text("[1, 2]"),                         # a list, not an object
    lambda d: (d / "run.json").write_text('{"m": "x"}'),                     # m not a number
    lambda d: (d / "run.json").write_text("{not json"),
    lambda d: ((d / "run.json").write_text('{"m": 0.01, "execute": "ensemble"}'),
               (d / "policy.onnx").write_bytes(b"not a model")),
])
def test_a_malformed_policy_folder_prints_fail_and_exits_1_without_a_traceback(tmp_path, capsys, make):
    folder = tmp_path / "policy"
    folder.mkdir()
    make(folder)
    code = main(["--runs-dir", str(tmp_path / "runs"), "--policy", str(folder), "--scene", "standard"],
                seeds=FEW, levels_ms=(0,))
    out = capsys.readouterr().out
    assert code == 1 and "FAIL" in out and str(folder) in out
    assert not (tmp_path / "runs").exists()                  # refused before any scoring or run folder


def test_a_real_policy_folder_scores_through_the_real_loader(tmp_path):
    folder = "vendor/teleop-il/models/state_policy_v2/copies_seed0"      # shipped with the pinned foundation
    code = main(["--runs-dir", str(tmp_path), "--policy", folder, "--scene", "standard", "--mode", "naive"],
                seeds=DEV_V2[:2], levels_ms=(0, 100))
    (out,) = tmp_path.iterdir()
    scene = json.loads((out / "result.json").read_text())["policies"][0]["scenes"][0]
    assert code == 0 and scene["async_equals_sync"] is True and scene["rows"][0]["successes"] == 2


def test_the_module_runs_as_a_command_without_pythonpath():
    import os
    import subprocess
    import sys
    done = subprocess.run([sys.executable, "-m", "rll.exec_scores", "--help"], check=False, capture_output=True,
                          text=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert done.returncode == 0 and "--scene" in done.stdout


def test_the_p5b_check_runs_even_when_naive_is_not_a_scored_mode(tmp_path):
    other = lambda chunk_fn, m, s: PolicyV2(chunk_fn, m=m, execute=s + 1)
    code, (folder,) = run(tmp_path, "--mode", "ensemble", sync_factory=other)
    scene = json.loads((folder / "result.json").read_text())["policies"][0]["scenes"][0]
    assert code == 1 and scene["async_equals_sync"] is False and [r["mode"] for r in scene["rows"]] == ["ensemble"] * 2
