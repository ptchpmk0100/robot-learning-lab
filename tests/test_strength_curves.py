"""A4: strength curves. Each kept stress condition at 1/3, 2/3 and 1 of its final range (the rule of Condition.halved),
the expert gate and null checks at every strength, a break point per policy, and a `check` that fails cleanly."""
import json
import math
from dataclasses import fields

import pytest
from teleop_il.evaluation import HoldPolicy
from teleop_il.expert import ExpertPolicy

from rll.condition import (
    DELAY,
    HEAVY_SLIPPERY,
    NOISE,
    PHYSICS,
    PHYSICS_SOFTNESS,
    PHYSICS_SOLVER,
    PHYSICS_TIMESTEP,
    PUSH,
    SIZE,
    START_POSE,
    TURNED,
)
from rll.condition_env import ConditionEnv
from rll.seeds import DEV_V2
from rll.strength_curves import STRENGTHS, break_point, main

FEW = DEV_V2[:4]
STRESSED = (TURNED, SIZE, HEAVY_SLIPPERY, START_POSE, PUSH, NOISE, DELAY, PHYSICS_TIMESTEP, PHYSICS_SOLVER,
            PHYSICS_SOFTNESS, PHYSICS)


# --- the scaling rule ---------------------------------------------------------------------------------------------

def test_the_strengths_are_fixed_in_advance():
    assert STRENGTHS == (1 / 3, 2 / 3, 1.0)


@pytest.mark.parametrize("c", STRESSED, ids=lambda c: c.name)
def test_scaling_by_one_half_is_the_halving_rule_and_by_one_is_the_condition(c):
    assert c.scaled(0.5) == c.halved()
    assert c.scaled(1.0) == c


def test_scaling_keeps_a_timing_axis_and_moves_the_others_toward_the_default():
    p = PUSH.scaled(1 / 3)
    assert p.push_step == PUSH.push_step
    assert p.push_speed == pytest.approx((0.2 / 3, 0.2 / 3))
    assert PHYSICS_TIMESTEP.scaled(1 / 3).substeps == pytest.approx((10 - 5 / 3, 10 + 10 / 3))


# --- the contract for a new axis: the ends of the range change something measured ---------------------------------

@pytest.mark.parametrize("c", STRESSED, ids=lambda c: c.name)
def test_the_lowest_and_full_strength_draw_differently_for_some_seed(c):
    """Strength is a new axis: its ends must change what a seed draws (the push step alone is a timing and stays)."""
    low, full = c.scaled(STRENGTHS[0]), c.scaled(STRENGTHS[-1])
    changed = {f.name for seed in DEV_V2[:20] for f in fields(low.draw(seed))
               if getattr(low.draw(seed), f.name) != getattr(full.draw(seed), f.name)}
    assert changed - {"push_step", "push_angle"}


def test_the_ends_of_the_strength_range_change_the_cube_yaw_read_from_the_simulator():
    def yaw(c, seed):
        pose = ConditionEnv(c).reset(seed)["cube_pose"]
        return abs(math.degrees(2 * math.atan2(pose[6], pose[3])))
    seeds = DEV_V2[:10]
    low = [yaw(TURNED.scaled(STRENGTHS[0]), s) for s in seeds]
    full = [yaw(TURNED.scaled(STRENGTHS[-1]), s) for s in seeds]
    assert max(low) <= 45 / 3 + 1e-6 < max(full)


# --- the break point ------------------------------------------------------------------------------------------------

def test_the_break_point_is_the_first_strength_where_a_policy_misses_the_gate():
    assert break_point([(1 / 3, 10, 10), (2 / 3, 8, 10), (1.0, 2, 10)]) == pytest.approx(2 / 3)
    assert break_point([(1 / 3, 9, 10), (2 / 3, 10, 10), (1.0, 9, 10)]) is None
    assert break_point([(1 / 3, 0, 10), (2 / 3, 10, 10), (1.0, 10, 10)]) == pytest.approx(1 / 3)


# --- the command ----------------------------------------------------------------------------------------------------

def _stress_result(tmp_path, entries=None):
    entries = entries if entries is not None else [
        {"name": "standard", "status": "kept", "expert": "aware", "final": {}},
        {"name": "turned", "status": "kept", "expert": "aware", "final": {"yaw_deg": [-45.0, 45.0]}},
        {"name": "size", "status": "dropped", "expert": "aware", "final": {"half_edge": [0.015, 0.025]}},
    ]
    path = tmp_path / "stress.json"
    path.write_text(json.dumps({"conditions": entries}))
    return path


def _run(tmp_path, policy_factory=lambda path: ExpertPolicy(), expert_factories=None, stress=None):
    runs = tmp_path / "runs"
    code = main(["--runs-dir", str(runs), "--stress-result", str(stress or _stress_result(tmp_path)),
                 "--policy", "a/policy"], seeds=FEW, policy_factory=policy_factory,
                expert_factories=expert_factories)
    folders = sorted(runs.iterdir()) if runs.exists() else []
    return code, folders


def test_the_command_scores_each_kept_condition_at_each_strength_and_writes_a_new_folder(tmp_path, capsys):
    code, (folder,) = _run(tmp_path)
    assert code == 0
    assert folder.name.endswith("-strength-curves")
    result = json.loads((folder / "result.json").read_text())
    assert [c["name"] for c in result["conditions"]] == ["turned"]          # standard has no range, size was dropped
    (turned,) = result["conditions"]
    assert [s["strength"] for s in turned["strengths"]] == pytest.approx(list(STRENGTHS))
    assert turned["strengths"][0]["range"] == {"yaw_deg": [-15.0, 15.0]}
    assert all(s["expert"]["successes"] == 4 and s["null_problems"] == [] for s in turned["strengths"])
    (policy,) = turned["policies"]
    assert policy["path"] == "a/policy" and policy["break_point"] is None
    assert [p["successes"] for p in policy["scores"]] == [4, 4, 4]
    assert result["passed"] is True and result["seeds"] == [FEW[0], FEW[-1]]
    table = (folder / "table.txt").read_text()
    assert table in capsys.readouterr().out and "turned" in table and "none" in table
    assert main(["check", str(folder / "result.json")]) == 0


def test_a_policy_that_does_nothing_breaks_at_the_lowest_strength_and_is_a_measurement_not_a_failure(tmp_path):
    code, (folder,) = _run(tmp_path, policy_factory=lambda path: HoldPolicy())
    result = json.loads((folder / "result.json").read_text())
    assert code == 0
    assert result["conditions"][0]["policies"][0]["break_point"] == pytest.approx(1 / 3)


def test_an_expert_below_the_gate_at_any_strength_fails_the_run(tmp_path, capsys):
    code, (folder,) = _run(tmp_path, expert_factories={"aware": HoldPolicy, "reactive": HoldPolicy})
    assert code == 1
    assert json.loads((folder / "result.json").read_text())["passed"] is False
    assert "FAIL" in capsys.readouterr().out
    assert main(["check", str(folder / "result.json")]) == 1


def test_failed_null_checks_fail_the_run(tmp_path, monkeypatch):
    import rll.strength_curves as sc
    monkeypatch.setattr(sc, "null_problems", lambda env, seeds: ["do-nothing policy succeeded 4/4"])
    code, (folder,) = _run(tmp_path)
    assert code == 1 and json.loads((folder / "result.json").read_text())["passed"] is False


@pytest.mark.parametrize("text", ["not json", "[]", '{"conditions": [{"name": "turned"}]}',
                                  '{"conditions": [{"name": "t", "status": "kept", "expert": "aware", "final": [1]}]}',
                                  '{"conditions": [{"name": "t", "status": "kept", "expert": "?", "final": {}}]}'])
def test_a_malformed_stress_result_prints_fail_and_exits_1_without_a_traceback(tmp_path, capsys, text):
    path = tmp_path / "bad.json"
    path.write_text(text)
    code, folders = _run(tmp_path, stress=path)
    assert code == 1 and folders == []
    assert "FAIL" in capsys.readouterr().out


# --- check ----------------------------------------------------------------------------------------------------------

def _good_result(tmp_path):
    _, (folder,) = _run(tmp_path)
    return json.loads((folder / "result.json").read_text())


def test_check_fails_when_the_recorded_verdict_or_break_point_disagrees_with_the_counts(tmp_path, capsys):
    good = _good_result(tmp_path)
    lie = json.loads(json.dumps(good))
    lie["conditions"][0]["strengths"][1]["expert"]["successes"] = 0          # expert missed the gate, verdict says pass
    bad_bp = json.loads(json.dumps(good))
    bad_bp["conditions"][0]["policies"][0]["break_point"] = 1.0
    for i, r in enumerate((lie, bad_bp)):
        p = tmp_path / f"r{i}.json"
        p.write_text(json.dumps(r))
        assert main(["check", str(p)]) == 1
    assert "FAIL" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["", "{", "null", "[]", '{"conditions": null, "passed": true}',
                                  '{"conditions": [{"name": "t"}], "passed": true}'])
def test_check_prints_fail_and_exits_1_on_a_malformed_file(tmp_path, capsys, text):
    p = tmp_path / "bad.json"
    p.write_text(text)
    assert main(["check", str(p)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_check_prints_fail_on_a_missing_file(tmp_path, capsys):
    assert main(["check", str(tmp_path / "nothing.json")]) == 1
    assert "FAIL" in capsys.readouterr().out
