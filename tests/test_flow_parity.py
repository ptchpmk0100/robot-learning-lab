"""P5-03: `python -m rll.flow_parity --policy DIR`: the host sampler over velocity.onnx equals policy.onnx within 1e-4 on
recorded observations; FAIL and exit 1 (no traceback) on a missing or malformed folder or a mismatch."""
import json
import shutil

import numpy as np
import pytest

from rll import flow_parity
from rll.train_design import main as train_main

DEMOS = "vendor/teleop-il/datasets/human_demos_100"


def _train(runs, seed):
    assert train_main(["--design", "flow", "--data", DEMOS, "--seed", str(seed), "--epochs", "1", "--train-episodes", "2",
                       "--runs-dir", str(runs)]) == 0
    return max(runs.iterdir())


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    return _train(runs, 0), _train(runs, 1)


def _copy(src, tmp_path, name="policy"):
    dst = tmp_path / name
    shutil.copytree(src, dst)
    return dst


def _run(folder, tmp_path, capsys):
    code = flow_parity.main(["--policy", str(folder), "--episodes", "2", "--runs-dir", str(tmp_path / "out")])
    return code, capsys.readouterr().out


def test_a_trained_flow_folder_passes_and_writes_a_result(folders, tmp_path, capsys):
    code, out = _run(folders[0], tmp_path, capsys)
    assert code == 0 and "PASS" in out
    (result_folder,) = (tmp_path / "out").iterdir()
    result = json.loads((result_folder / "result.json").read_text())
    assert result["passed"] and result["max_abs_diff"] <= 1e-4 and result["rows"] > 0 and result["steps"] == 10


def test_a_velocity_graph_from_another_training_seed_fails(folders, tmp_path, capsys):
    folder = _copy(folders[0], tmp_path)
    (folder / "velocity.onnx").unlink()
    shutil.copy(folders[1] / "velocity.onnx", folder / "velocity.onnx")
    run = json.loads((folder / "run.json").read_text())
    run["flow"]["velocity_onnx_sha256"] = json.loads((folders[1] / "run.json").read_text())["flow"]["velocity_onnx_sha256"]
    (folder / "run.json").write_text(json.dumps(run))
    code, out = _run(folder, tmp_path, capsys)
    assert code == 1 and "FAIL" in out and "difference" in out


def test_a_graph_that_does_not_match_its_recorded_hash_fails(folders, tmp_path, capsys):
    folder = _copy(folders[0], tmp_path)
    (folder / "velocity.onnx").unlink()
    shutil.copy(folders[1] / "velocity.onnx", folder / "velocity.onnx")
    code, out = _run(folder, tmp_path, capsys)
    assert code == 1 and "FAIL" in out and "sha256" in out


def test_baked_noise_that_is_not_the_declared_generator_seed_fails(folders, tmp_path, capsys):
    folder = _copy(folders[0], tmp_path)
    run = json.loads((folder / "run.json").read_text())
    run["flow"]["noise_seed"] = 1
    (folder / "run.json").write_text(json.dumps(run))
    code, out = _run(folder, tmp_path, capsys)
    assert code == 1 and "FAIL" in out and "noise" in out


@pytest.mark.parametrize("damage", ["missing folder", "no velocity.onnx", "no noise.npy", "run.json not json",
                                    "run.json a list", "no flow block", "steps a string", "noise wrong shape",
                                    "velocity.onnx garbage", "no policy.onnx", "policy.onnx garbage",
                                    "y_mean two numbers", "y_std a string", "closed_scale a string", "closed_scale true"])
def test_a_missing_or_malformed_folder_prints_fail_and_exits_1(folders, tmp_path, capsys, damage):
    folder = _copy(folders[0], tmp_path)
    run = json.loads((folder / "run.json").read_text())
    if damage == "missing folder":
        folder = tmp_path / "nowhere"
    elif damage == "no velocity.onnx":
        (folder / "velocity.onnx").unlink()
    elif damage == "no noise.npy":
        (folder / "noise.npy").unlink()
    elif damage == "run.json not json":
        (folder / "run.json").write_text("{not json")
    elif damage == "run.json a list":
        (folder / "run.json").write_text("[1, 2]")
    elif damage == "no flow block":
        del run["flow"]
        (folder / "run.json").write_text(json.dumps(run))
    elif damage == "steps a string":
        run["flow"]["steps"] = "10"
        (folder / "run.json").write_text(json.dumps(run))
    elif damage == "noise wrong shape":
        (folder / "noise.npy").unlink()
        np.save(folder / "noise.npy", np.zeros((3, 4), np.float32))
    elif damage == "velocity.onnx garbage":
        (folder / "velocity.onnx").unlink()
        (folder / "velocity.onnx").write_bytes(b"not a graph")
        run["flow"]["velocity_onnx_sha256"] = flow_parity.sha256(folder / "velocity.onnx")
        (folder / "run.json").write_text(json.dumps(run))
    elif damage == "no policy.onnx":
        (folder / "policy.onnx").unlink()
    elif damage == "policy.onnx garbage":
        (folder / "policy.onnx").unlink()
        (folder / "policy.onnx").write_bytes(b"not a graph")
        run["flow"]["policy_onnx_sha256"] = flow_parity.sha256(folder / "policy.onnx")
        (folder / "run.json").write_text(json.dumps(run))
    elif damage == "y_mean two numbers":
        run["flow"]["y_mean"] = run["flow"]["y_mean"][:2]
        (folder / "run.json").write_text(json.dumps(run))
    elif damage == "y_std a string":
        run["flow"]["y_std"] = "1, 1, 1"
        (folder / "run.json").write_text(json.dumps(run))
    elif damage == "closed_scale a string":
        run["flow"]["closed_scale"] = "4"
        (folder / "run.json").write_text(json.dumps(run))
    elif damage == "closed_scale true":
        run["flow"]["closed_scale"] = True
        (folder / "run.json").write_text(json.dumps(run))
    code, out = _run(folder, tmp_path, capsys)
    assert code == 1 and out.startswith("FAIL"), out
