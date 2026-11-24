"""A2: progress metrics beyond lift / no lift. Seams: `metrics` on hand-built traces (values worked out by hand here), `record_episode`, `run`."""
from __future__ import annotations

import json

import numpy as np
import pytest
from teleop_il.env import Env
from teleop_il.expert import ExpertPolicy, grasp_point

from rll import browser_parity as bp
from rll import progress_metrics as pm
from rll import seeds as rll_seeds

LOW = (-1.0, -1.0, -1.0, -1.0, -1.0, 0.0)
HIGH = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
CUBE = (0.2, 0.0, 0.02, 1.0, 0.0, 0.0, 0.0)


def _trace(steps=6, lift=None, ee=None, joints=None):
    lift = np.zeros(steps) if lift is None else np.asarray(lift, float)
    steps = len(lift)
    joints = np.zeros((steps, 6)) if joints is None else np.asarray(joints, float)
    ee = np.tile(np.array([0.2, 0.0, 0.5]), (steps, 1)) if ee is None else np.asarray(ee, float)
    return pm.Trace(joints=joints, cube_pose=np.tile(CUBE, (steps, 1)), ee=ee, lift_height=lift, command=np.zeros((steps, 6)), dt=0.05)


def test_min_grasp_distance_is_the_closest_approach():
    target = grasp_point(CUBE[:3])
    ee = np.array([target + [0.03, 0.04, 0.0], target + [0.3, 0.0, 0.0], target + [0.0, 0.0, 0.1]])   # distances 0.05, 0.3, 0.1
    assert pm.metrics(_trace(lift=[0, 0, 0], ee=ee), LOW, HIGH)["min_grasp_distance_m"] == pytest.approx(0.05)
    ee[1] = target
    assert pm.metrics(_trace(lift=[0, 0, 0], ee=ee), LOW, HIGH)["min_grasp_distance_m"] == pytest.approx(0.0, abs=1e-12)


def test_time_to_lift_is_the_first_crossing_in_seconds():
    m = pm.metrics(_trace(lift=[0, 0.02, 0.049, 0.051, 0.06, 0.04]), LOW, HIGH)
    assert m["time_to_lift_s"] == pytest.approx(4 * 0.05)         # index 3 is the fourth control step
    assert pm.metrics(_trace(lift=[0, 0.02, 0.05, 0.04]), LOW, HIGH)["time_to_lift_s"] is None     # exactly 0.05 is not above it


@pytest.mark.parametrize(("lift", "slips"), [
    ([0, 0.03, 0.005, 0.03, 0.004, 0.0], 2),
    ([0, 0.03, 0.06, 0.06, 0.06], 0),                         # lifted and held
    ([0, 0.015, 0.011, 0.015, 0.012], 0),                     # never up 20 mm
    ([0, 0.03, 0.015, 0.03, 0.0], 1),                         # 15 mm is not a drop; 0 is
    ([0, 0.0, 0.0], 0),
])
def test_grasp_slips_count_falls_after_a_lift(lift, slips):
    assert pm.metrics(_trace(lift=lift), LOW, HIGH)["grasp_slips"] == slips


def test_joint_limit_hits_count_steps_not_joints():
    joints = np.zeros((5, 6))
    joints[1, 2] = 1.0 - 0.0005          # inside 1e-3 of the upper bound
    joints[3, 0] = -1.0                  # on the lower bound
    joints[3, 1] = 1.0                   # a second joint in the same step: still one step
    joints[4, 5] = 1.0                   # the gripper is not an arm joint
    assert pm.metrics(_trace(lift=[0] * 5, joints=joints), LOW, HIGH)["joint_limit_hits"] == 2


def test_smoothness_is_the_rms_second_difference_of_the_arm_joints():
    t = np.arange(6)
    straight = np.stack([0.1 * t] * 6, axis=1)
    assert pm.metrics(_trace(lift=[0] * 6, joints=straight), LOW, HIGH)["smoothness_rad_per_step2"] == pytest.approx(0.0, abs=1e-12)
    curved = np.stack([0.5 * t ** 2] * 6, axis=1)                  # second difference 1.0 for every arm joint
    curved[:, 5] = np.random.default_rng(0).normal(0, 5, 6)         # the gripper is left out
    assert pm.metrics(_trace(lift=[0] * 6, joints=curved), LOW, HIGH)["smoothness_rad_per_step2"] == pytest.approx(1.0)
    mixed = np.zeros((4, 6))
    mixed[:, 0] = [0, 0, 3, 3]                                      # second differences 3, -3 on one joint of five
    assert pm.metrics(_trace(lift=[0] * 4, joints=mixed), LOW, HIGH)["smoothness_rad_per_step2"] == pytest.approx(np.sqrt((9 + 9) / 10))


def test_a_trace_too_short_for_a_second_difference_has_no_smoothness():
    assert pm.metrics(_trace(lift=[0, 0]), LOW, HIGH)["smoothness_rad_per_step2"] is None


def test_record_episode_keeps_every_control_step():
    env = Env()
    trace, success = pm.record_episode(env, bp.make_hold(), 20000)
    assert not success and len(trace.joints) == len(trace.lift_height) == len(trace.ee) == len(trace.command) == 300
    assert trace.joints.shape == (300, 6) and trace.cube_pose.shape == (300, 7) and trace.dt == pytest.approx(0.05)
    assert trace.lift_height.max() < 0.005


def test_metrics_of_a_real_expert_lift_equal_an_independent_computation():
    """The same recorded rollout, recomputed here with plain loops written separately from `metrics`."""
    env = Env()
    trace, success = pm.record_episode(env, ExpertPolicy(), 20000)
    assert success
    got = pm.metrics(trace, LOW, HIGH)
    best = min(float(np.linalg.norm(trace.ee[t] - grasp_point(trace.cube_pose[t, :3]))) for t in range(len(trace.ee)))
    first = next(t for t in range(len(trace.lift_height)) if trace.lift_height[t] > 0.05)
    second = [sum((trace.joints[t + 1, j] - 2 * trace.joints[t, j] + trace.joints[t - 1, j]) ** 2 for j in range(5))
              for t in range(1, len(trace.joints) - 1)]
    assert got["min_grasp_distance_m"] == pytest.approx(best)
    assert got["time_to_lift_s"] == pytest.approx((first + 1) * trace.dt)
    assert got["smoothness_rad_per_step2"] == pytest.approx(np.sqrt(sum(second) / (5 * len(second))))
    assert got["grasp_slips"] == 0 and got["steps"] == len(trace.joints)


def test_seeds_are_the_existing_dev_v2_block():
    assert pm.METRIC_SEEDS == rll_seeds.DEV_V2


def test_run_passes_and_writes_a_new_folder(tmp_path, capsys):
    assert pm.main(["run", "--runs", str(tmp_path), "--seeds", "3"]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "expert" in out and "do-nothing" in out
    (folder,) = list(tmp_path.iterdir())
    res = json.loads((folder / "results.json").read_text())
    assert set(res["policies"]) == {"expert", "policy_v2", "do_nothing", "random"} and len(res["policies"]["expert"]) == 3
    assert pm.main(["run", "--runs", str(tmp_path), "--seeds", "3"]) == 0 and len(list(tmp_path.iterdir())) == 2


def test_run_fails_when_metrics_never_see_a_lift(tmp_path, capsys, monkeypatch):
    """Negative control: a metrics function that never reports a lift disagrees with the harness's success flag."""
    real = pm.metrics
    monkeypatch.setattr(pm, "metrics", lambda *a, **k: {**real(*a, **k), "time_to_lift_s": None})
    assert pm.main(["run", "--runs", str(tmp_path), "--seeds", "2"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_metrics_name_the_joints_that_hit_a_limit():
    joints = np.zeros((4, 6))
    joints[1, 3] = 1.0                 # joint 3 (wrist_flex) on its upper bound
    joints[2, 3] = 1.0
    joints[3, 0] = -1.0                # joint 0 (shoulder_pan) on its lower bound
    got = pm.metrics(_trace(lift=[0] * 4, joints=joints), LOW, HIGH)
    assert got["limit_hit_joints"] == ["shoulder_pan", "wrist_flex"] and got["joint_limit_hits"] == 3
    assert pm.metrics(_trace(lift=[0] * 4), LOW, HIGH)["limit_hit_joints"] == []


def test_limit_hits_and_slips_of_a_real_expert_lift_with_the_real_limits():
    """Review finding: the real-limit path and these two metrics had no independent recomputation on a recorded episode."""
    from rll.limits import Limits
    env, limits = Env(), Limits.default()
    trace, _ = pm.record_episode(env, ExpertPolicy(), 20000)
    got = pm.metrics(trace, limits.low, limits.high)
    hits = sum(any(trace.joints[t, j] <= limits.low[j] + 1e-3 or trace.joints[t, j] >= limits.high[j] - 1e-3 for j in range(5))
               for t in range(len(trace.joints)))
    assert got["joint_limit_hits"] == hits and hits > 0
    assert got["limit_hit_joints"] == ["wrist_flex"]


def _fake_policies(**overrides):
    real = pm._policies()
    return lambda: {**real, **overrides}


def test_run_fails_when_a_do_nothing_episode_shows_a_lift(tmp_path, capsys, monkeypatch):
    """Negative control: metrics that report a lift for a constant (do-nothing) command are caught by the cross-check."""
    real = pm.metrics

    def lying(trace, low, high):
        out = real(trace, low, high)
        return {**out, "time_to_lift_s": 1.0} if float(np.ptp(trace.command, axis=0).max()) < 1e-9 else out
    monkeypatch.setattr(pm, "metrics", lying)
    code = pm.main(["run", "--runs", str(tmp_path), "--seeds", "2"])
    assert code == 1 and "do-nothing seed" in capsys.readouterr().out


def test_run_fails_when_the_expert_gate_fails(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(pm, "_policies", _fake_policies(expert=bp.make_hold))
    assert pm.main(["run", "--runs", str(tmp_path), "--seeds", "2"]) == 1
    assert "below the gate" in capsys.readouterr().out


def test_run_fails_when_a_null_policy_lifts(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(pm, "_policies", _fake_policies(random=ExpertPolicy, do_nothing=ExpertPolicy))
    assert pm.main(["run", "--runs", str(tmp_path), "--seeds", "2"]) == 1
    out = capsys.readouterr().out
    assert "do-nothing lifted" in out and "random lifted" in out


def test_missing_policy_file_is_a_fail_not_a_traceback(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(bp, "POLICY_FOLDER", tmp_path / "nope")
    assert pm.main(["run", "--runs", str(tmp_path / "runs"), "--seeds", "1"]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "Traceback" not in out
