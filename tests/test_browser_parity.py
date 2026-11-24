"""O2: the fixtures the browser check reads (seams S2 and the seed test). The fixture folder is built once per module."""
from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest
from teleop_il.env import Env, build_model
from teleop_il.evaluation import DEV_SEEDS, HELD_OUT_SEEDS

from rll import browser_parity as bp
from rll import seeds as rll_seeds


def test_browser_seeds_are_dev_seeds():
    assert bp.BROWSER_SEEDS == tuple(range(20_000, 20_010))
    assert set(bp.BROWSER_SEEDS) <= set(DEV_SEEDS)
    assert not set(bp.BROWSER_SEEDS) & set(HELD_OUT_SEEDS)
    below = [v for v in vars(rll_seeds).values() if isinstance(v, tuple) and v and isinstance(v[0], int)]
    for block in below:
        assert not set(bp.BROWSER_SEEDS) & set(block)
    assert max(bp.NULL_SEEDS) < 20_100 and set(bp.NULL_SEEDS) == set(DEV_SEEDS)


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    return bp.write_fixtures(tmp_path_factory.mktemp("runs"), seeds=bp.BROWSER_SEEDS[:3], null_seeds=bp.NULL_SEEDS[:3])


def _read(folder, name):
    return json.loads((folder / name).read_text())


def test_fixture_model_matches_build_model(fixtures):
    """The binary model is lossless: every array equals the one `build_model` compiles (an XML export did not: 6 digits)."""
    for name, with_cube in (("scene.mjb", True), ("ik.mjb", False)):
        ref = build_model(with_cube=with_cube)
        got = mujoco.MjModel.from_binary_path(str(fixtures / "scene" / name))
        for field in ("nq", "nv", "nu", "nbody", "ngeom", "nmesh", "njnt", "nsite", "ncam", "nlight"):
            assert getattr(got, field) == getattr(ref, field), field
        for field in ("body_mass", "body_pos", "body_quat", "body_inertia", "geom_pos", "geom_quat", "geom_size", "geom_friction",
                      "geom_solref", "geom_contype", "geom_conaffinity", "geom_condim", "geom_priority", "jnt_range",
                      "jnt_axis", "dof_armature", "dof_damping", "dof_frictionloss", "actuator_ctrlrange",
                      "actuator_forcerange", "actuator_gainprm", "actuator_biasprm", "site_pos", "qpos0", "mesh_vert"):
            np.testing.assert_array_equal(getattr(got, field), getattr(ref, field), err_msg=field)
        for field in ("timestep", "impratio", "integrator", "cone", "iterations", "ls_iterations"):
            assert getattr(got.opt, field) == getattr(ref.opt, field), field


def test_fixture_episode_matches_env_reset(fixtures):
    env = Env()
    episodes = _read(fixtures, "episodes.json")["episodes"]
    assert [e["seed"] for e in episodes] == list(bp.BROWSER_SEEDS[:3])
    for e in episodes:
        cube = env.reset(e["seed"])["cube_pose"]
        assert (e["x"], e["y"]) == (float(cube[0]), float(cube[1]))      # 17 significant digits survive JSON


def test_fixture_constants_come_from_env(fixtures):
    c = _read(fixtures, "episodes.json")["constants"]
    env = Env()
    assert c["substeps"] == env._substeps
    assert c["hold_steps"] == 20 and c["max_steps"] == 300
    assert c["home"] == [float(v) for v in env._home]


def test_recorded_outcomes_equal_a_fresh_python_rollout(fixtures):
    """The 'python' side of every later comparison is what this repository's own Env gives, rerun here."""
    hold = _read(fixtures, "python_hold.json")
    rerun = bp.python_outcome(bp.make_hold, hold["episodes"][0]["seed"])
    first = hold["episodes"][0]
    assert first["success"] == rerun["success"] and first["steps"] == rerun["steps"]
    assert first["cube_z"] == rerun["cube_z"]


def test_random_actions_are_the_harness_random_policy(fixtures):
    from teleop_il.evaluation import RandomPolicy
    env = Env()
    pol = RandomPolicy(*env.action_bounds, seed=0)
    pol.reset()
    seq = np.array(_read(fixtures, "random_actions.json")["actions"])
    assert seq.shape == (300, 6)
    np.testing.assert_array_equal(seq[:5], np.array([pol(None) for _ in range(5)]))


def test_fixture_folder_is_new_each_time(tmp_path):
    a = bp.write_fixtures(tmp_path, seeds=bp.BROWSER_SEEDS[:1], null_seeds=bp.NULL_SEEDS[:1])
    b = bp.write_fixtures(tmp_path, seeds=bp.BROWSER_SEEDS[:1], null_seeds=bp.NULL_SEEDS[:1])
    assert a != b and a.exists() and b.exists()


def test_fixture_policy_is_the_pinned_vendor_file(fixtures):
    import hashlib
    vendor = bp.POLICY_FOLDER / "policy.onnx"
    copy = fixtures / "policy" / "policy.onnx"
    assert hashlib.sha256(copy.read_bytes()).hexdigest() == hashlib.sha256(vendor.read_bytes()).hexdigest()
    info = _read(fixtures, "run.json")["policy"]
    assert info["sha256"] == hashlib.sha256(copy.read_bytes()).hexdigest() and info["m"] == 0.01
    assert info["execute"] == "ensemble"


def test_policy_trace_replays_in_python(fixtures):
    """What the browser is compared with is internally consistent: a fresh controller and the ONNX network reproduce the
    recorded rows (so the JS tests compare with real Python behaviour, not with a stale file)."""
    from teleop_il.controller import GripperController
    from teleop_il.policy_v2 import OnnxPolicyV2, features
    trace = _read(fixtures, "policy_trace.json")
    ctrl = GripperController()
    net = OnnxPolicyV2(fixtures / "policy" / "policy.onnx")
    rows = trace["episodes"][0]["steps"]
    assert len(rows) > 20
    for row in (rows[0], rows[len(rows) // 2], rows[-1]):
        np.testing.assert_array_equal(ctrl.command(row["joints"], row["target"], row["closed"]), row["command"])
        np.testing.assert_array_equal(ctrl.gripper_position(row["joints"]), row["ee"])
        np.testing.assert_array_equal(features(row["joints"], row["cube_pose"], row["ee"]), np.float32(row["features"]))
        np.testing.assert_array_equal(net.actions(np.float32(row["features"])[None])[0], np.array(row["chunk"], np.float32))


def test_policy_outcomes_match_the_trace(fixtures):
    trace = _read(fixtures, "policy_trace.json")["episodes"]
    out = _read(fixtures, "python_policy.json")["episodes"]
    assert [e["seed"] for e in trace] == [e["seed"] for e in out] == list(bp.BROWSER_SEEDS[:3])
    for t, o in zip(trace, out, strict=True):
        assert len(t["steps"]) == o["steps"]


def test_random_trace_ends_where_the_outcome_ends(fixtures):
    trace = _read(fixtures, "python_random_trace.json")["episodes"]
    out = {e["seed"]: e for e in _read(fixtures, "python_random.json")["episodes"]}
    assert [e["seed"] for e in trace] == list(bp.BROWSER_SEEDS[:3])
    for e in trace:
        assert len(e["rows"]) == out[e["seed"]]["steps"]
        assert e["rows"][-1][6:] == out[e["seed"]]["cube_pose"][:3]


def test_onnx_equals_pytorch_on_recorded_observations(fixtures):
    """Plan decision 6: the exported network within 1e-4 of the PyTorch checkpoint it came from, on observations the policy met.
    (The browser's network is compared with ONNX Runtime in web/test/policy.test.mjs; this closes the chain to PyTorch.)"""
    torch = pytest.importorskip("torch")
    from teleop_il.policy_v2 import OnnxPolicyV2, _model_class, torch_actions
    state = torch.load(bp.POLICY_FOLDER / "policy.pt", map_location="cpu")
    model = _model_class()(state["x_mean"], state["x_std"], state["y_mean"], state["y_std"], 20, state["net.0.weight"].shape[0])
    model.load_state_dict(state)
    model.eval()
    rows = _read(fixtures, "policy_trace.json")["episodes"][0]["steps"]
    x = np.array([r["features"] for r in rows], np.float32)
    assert len(x) > 20
    gap = float(np.abs(OnnxPolicyV2(fixtures / "policy" / "policy.onnx").actions(x) - torch_actions(model, x)).max())
    assert gap < 1e-4, gap
