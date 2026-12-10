"""P1: the cube-tracking scenario (an expert lift with a 1 s camera occlusion) and its check. Seams: `lift_scenario`, `track`,
`measurements`, `run`."""
from __future__ import annotations

import json

import numpy as np
import pytest
from teleop_il.env import CUBE_HALF
from teleop_il.evaluation import DEV_SEEDS, HELD_OUT_SEEDS

from rll import cube_tracking as ct
from rll import seeds as rll_seeds

SEEDS = DEV_SEEDS[:3]


@pytest.fixture(scope="module")
def scenarios():
    return {s: ct.lift_scenario(s) for s in SEEDS}


def test_seeds_are_dev_seeds_with_no_overlap():
    assert set(ct.TRACK_SEEDS) == set(DEV_SEEDS)
    assert not set(ct.TRACK_SEEDS) & set(HELD_OUT_SEEDS)
    for block in [v for v in vars(rll_seeds).values() if isinstance(v, tuple) and v and isinstance(v[0], int)]:
        assert not set(ct.TRACK_SEEDS) & set(block)


def test_scenario_is_a_lift_with_an_occlusion_after_the_cube_rises(scenarios):
    for sc in scenarios.values():
        assert sc.success
        assert sc.truth.shape == sc.ee.shape == (len(sc.closed), 3)
        start = sc.occlusion.start
        assert sc.truth[start - 1, 2] <= CUBE_HALF + ct.RISE_M < sc.truth[start, 2]
        assert sc.occlusion.stop - start == ct.OCCLUSION_STEPS
        assert sc.occlusion.stop <= len(sc.truth)
        assert sc.closed[start - 1], "the jaws are commanded closed before the cube rises"


def test_camera_noise_has_the_stated_sigma():
    noise = ct.measurements(0, 5000)
    assert noise.shape == (5000, 3)
    assert noise.std() == pytest.approx(ct.CAMERA_SIGMA, rel=0.05)
    np.testing.assert_array_equal(ct.measurements(0, 10), ct.measurements(0, 10))
    assert not np.array_equal(ct.measurements(0, 10), ct.measurements(1, 10))


def test_fused_estimate_stays_inside_the_budget_through_the_occlusion(scenarios):
    for seed, sc in scenarios.items():
        err = ct.track(sc, "fused", seed).error
        assert err[sc.occlusion].max() < ct.BUDGET_M, (seed, err[sc.occlusion].max())


def test_controls_exceed_the_budget(scenarios):
    """Without fusion the scenario is hard: a camera-only constant-velocity filter and holding the last measurement both drift."""
    for seed, sc in scenarios.items():
        for mode in ("camera", "hold"):
            assert ct.track(sc, mode, seed).error[sc.occlusion].max() > ct.BUDGET_M, (seed, mode)


def test_the_filter_does_not_read_the_true_cube_inside_the_occlusion(scenarios):
    seed, sc = SEEDS[0], scenarios[SEEDS[0]]
    base = ct.track(sc, "fused", seed).estimate
    garbled = sc.truth.copy()
    garbled[sc.occlusion] = np.random.default_rng(9).normal(0, 1, (ct.OCCLUSION_STEPS, 3))
    other = ct.track(ct.replace_truth(sc, garbled), "fused", seed).estimate
    np.testing.assert_array_equal(base[sc.occlusion], other[sc.occlusion])


def test_a_wrong_held_offset_is_caught(scenarios, monkeypatch):
    """Negative control: tell the filter the cube hangs 6 cm below the gripper; the budget check must fail."""
    monkeypatch.setattr(ct, "HELD_OFFSET", np.array([0.0, 0.0, -0.06]))
    seed, sc = SEEDS[0], scenarios[SEEDS[0]]
    assert ct.track(sc, "fused", seed).error[sc.occlusion].max() > ct.BUDGET_M


def test_run_passes_and_writes_a_new_folder(tmp_path, capsys):
    code = ct.main(["run", "--runs", str(tmp_path), "--seeds", "3"])
    out = capsys.readouterr().out
    assert code == 0 and "PASS" in out
    (folder,) = list(tmp_path.iterdir())
    res = json.loads((folder / "results.json").read_text())
    assert res["budget_m"] == ct.BUDGET_M and len(res["episodes"]) == 3
    assert ct.main(["run", "--runs", str(tmp_path), "--seeds", "3"]) == 0
    assert len(list(tmp_path.iterdir())) == 2


def test_pass_line_states_how_often_the_controls_exceed_the_budget(tmp_path, capsys, monkeypatch):
    """The control gate is "more than half the seeds". With the simulator stubbed so the controls exceed the budget on only 51 of 100
    seeds, the run passes, and the PASS line must give the counts instead of saying the controls exceed it without qualification."""
    steps = 40

    def fake_scenario(seed, env=None):
        return ct.Scenario(seed, np.zeros((steps, 3)), np.zeros((steps, 3)), np.ones(steps, bool), slice(10, 30), True)

    def fake_track(sc, mode, seed):
        over = ct.TRACK_SEEDS.index(seed) < 51
        err = 0.001 if mode == "fused" else (0.050 if over else 0.002)
        return ct.Track(np.zeros((steps, 3)), np.full(steps, err), np.full(steps, 3.0))

    monkeypatch.setattr(ct, "Env", lambda: None)
    monkeypatch.setattr(ct, "lift_scenario", fake_scenario)
    monkeypatch.setattr(ct, "track", fake_track)
    assert ct.main(["run", "--runs", str(tmp_path), "--seeds", "100"]) == 0
    out = capsys.readouterr().out
    assert "both controls exceed it" not in out
    assert "camera-only exceeds it on 51 of 100 seeds" in out and "hold on 51 of 100" in out


def test_run_fails_when_the_budget_is_unreachable(tmp_path, capsys):
    assert ct.main(["run", "--runs", str(tmp_path), "--seeds", "2", "--budget-m", "1e-6"]) == 1
    assert "FAIL" in capsys.readouterr().out
