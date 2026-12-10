"""E1a: the ablation script. Each cell feeds the policy a chosen mix of true and estimated cube pose; the policy's own
input never contains the orientation; a missing or malformed policy folder prints FAIL and exits 1."""
import importlib.util
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
from teleop_il.env import Env
from teleop_il.expert import ExpertPolicy
from teleop_il.policy_v2 import features

from rll.estimated_env import EstimatedEnv
from rll.seeds import ESTIMATOR_TUNE_SEEDS

_SPEC = importlib.util.spec_from_file_location("estimator_ablation",
                                               Path(__file__).parents[1] / "scripts" / "estimator_ablation.py")
ablation = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ablation)

SEED = ESTIMATOR_TUNE_SEEDS[0]
TILT = [math.cos(0.3), math.sin(0.3), 0.0, 0.0]


def _tilted_view(env):
    """The observation after the cube has been put in a known tilted, shifted, raised pose (no physics step)."""
    env.reset(SEED)
    a = env._cube_qadr
    env.data.qpos[a:a + 3] += [0.005, 0.004, 0.02]
    env.data.qpos[a + 3:a + 7] = TILT
    mujoco.mj_forward(env.model, env.data)
    return env._observed(env._obs()), env.data.qpos[a:a + 3].copy()


@pytest.mark.parametrize("position", ["true", "estimated", "est-xy", "est-z"])
@pytest.mark.parametrize("orientation", ["true", "identity"])
def test_each_cell_gives_the_policy_that_position_and_that_orientation(position, orientation):
    obs, truth = _tilted_view(ablation.AblationEnv(position, orientation))
    reference, _ = _tilted_view(EstimatedEnv())
    estimate = reference["cube_pose"][:3]
    assert np.linalg.norm(estimate - truth) > 1e-4                       # the two differ, so the mix is visible
    expected = {"true": truth, "estimated": estimate, "est-xy": [*estimate[:2], truth[2]],
                "est-z": [*truth[:2], estimate[2]]}[position]
    np.testing.assert_allclose(obs["cube_pose"][:3], expected, atol=1e-12)
    np.testing.assert_allclose(obs["cube_pose"][3:], TILT if orientation == "true" else [1, 0, 0, 0], atol=1e-12)


def test_the_state_policy_input_does_not_contain_the_cube_orientation():
    joints, ee = np.arange(6) * 0.1, np.array([0.2, 0.0, 0.1])
    upright = features(joints, np.array([0.22, 0.03, 0.04, 1, 0, 0, 0]), ee)
    tilted = features(joints, np.array([0.22, 0.03, 0.04, *TILT]), ee)
    np.testing.assert_array_equal(upright, tilted)


def _run(tmp_path, *extra, factory=lambda path: ExpertPolicy(), seeds=ESTIMATOR_TUNE_SEEDS[:2]):
    code = ablation.main(["--runs-dir", str(tmp_path), "--policy", "some/policy", *extra], seeds=seeds,
                         policy_factory=factory)
    return code, sorted(tmp_path.iterdir())


def test_the_command_writes_the_cells_with_per_seed_outcomes_and_null_checks(tmp_path, capsys):
    code, (folder,) = _run(tmp_path)
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and folder.name.endswith("-estimator-ablation")
    assert result["seeds"] == [SEED, SEED + 1] and result["null_problems"] == []
    assert result["command"][:7] == ["env", "-u", "PYTHONPATH", "uv", "run", "python", "scripts/estimator_ablation.py"]
    cells = result["policies"][0]["cells"]
    assert [(c["position"], c["orientation"]) for c in cells] == list(ablation.CELLS)
    assert all(c["n"] == 2 and len(c["per_seed"]) == 2 and c["successes"] == sum(c["per_seed"]) for c in cells)
    assert (folder / "table.txt").read_text() in capsys.readouterr().out


def test_the_default_cells_are_the_2x2_and_the_two_axis_splits():
    assert set(ablation.CELLS) >= {("true", "true"), ("true", "identity"), ("estimated", "true"), ("estimated", "identity"),
                                   ("est-xy", "identity"), ("est-z", "identity")}


def test_a_chosen_cell_is_the_only_one_run(tmp_path):
    _, (folder,) = _run(tmp_path, "--cell", "true:identity")
    cells = json.loads((folder / "result.json").read_text())["policies"][0]["cells"]
    assert [(c["position"], c["orientation"]) for c in cells] == [("true", "identity")]


def test_it_runs_on_the_tuning_seeds_by_default():
    import inspect
    assert inspect.signature(ablation.main).parameters["seeds"].default is ESTIMATOR_TUNE_SEEDS


def _folder(tmp_path, run_json, onnx=b"not a model"):
    folder = tmp_path / "policy"
    folder.mkdir()
    if run_json is not None:
        (folder / "run.json").write_text(run_json)
    if onnx is not None:
        (folder / "policy.onnx").write_bytes(onnx)
    return folder


@pytest.mark.parametrize("run_json, onnx", [(None, None), ("not json", b""), ("[]", b""), ('{"m": 0.01}', b""),
                                            ('{"m": 0.01, "execute": "ensemble"}', b"not a model"),
                                            ('{"m": 0.01, "execute": "ensemble"}', None)])
def test_a_missing_or_malformed_policy_folder_prints_fail_and_exits_1_before_scoring(tmp_path, capsys, run_json, onnx):
    folder = _folder(tmp_path, run_json, onnx)
    runs = tmp_path / "runs"
    code = ablation.main(["--runs-dir", str(runs), "--policy", str(folder)])
    assert code == 1 and capsys.readouterr().out.startswith("FAIL") and not runs.exists()


def test_a_policy_folder_that_does_not_exist_fails_too(tmp_path, capsys):
    assert ablation.main(["--runs-dir", str(tmp_path / "runs"), "--policy", str(tmp_path / "nowhere")]) == 1
    assert capsys.readouterr().out.startswith("FAIL")


def test_failing_null_checks_make_the_command_exit_1(tmp_path, monkeypatch):
    monkeypatch.setattr(ablation, "null_problems", lambda env, seeds: ["do-nothing policy succeeded 1/2"])
    code, (folder,) = _run(tmp_path, "--cell", "true:true")
    assert code == 1 and json.loads((folder / "result.json").read_text())["null_problems"]


def test_the_true_true_cell_is_the_plain_simulator(tmp_path):
    env, plain = ablation.AblationEnv("true", "true"), Env()
    np.testing.assert_array_equal(env.reset(SEED)["cube_pose"], plain.reset(SEED)["cube_pose"])
