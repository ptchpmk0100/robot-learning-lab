"""J1 seam S4: the safety_scores command: each policy scored unfiltered and filtered under the limit monitor, with null
checks through the filter. Exit 0 only if the filtered runs break no limit, the nulls pass, the score is not lower, and
every limit was broken somewhere by the unfiltered run (a limit nobody tried to break has not been checked)."""
import inspect
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
from teleop_il.evaluation import HoldPolicy
from teleop_il.expert import ExpertPolicy

import rll.safety_scores as ss
from rll.condition import PUSH, STANDARD
from rll.limits import Limits
from rll.safety_filter import SafetyFilter
from rll.safety_scores import filter_limits, main
from rll.seeds import DEV_V2, SAFETY_TUNE_SEEDS

FEW = DEV_V2[:3]
LIMITS = replace(Limits.default(), joint_tolerance=0.01)      # the stand-in slams 16 mrad past a range unfiltered, 8 mrad filtered


class Slam:
    """A stand-in policy that breaks every limit if nothing stops it: the pan swings between its limits, the shoulder dives
    toward the table, and the gripper slams open and shut, all every 20 control steps."""

    def __init__(self):
        self._t = 0

    def reset(self):
        self._t = 0

    def __call__(self, obs):
        phase = (self._t // 20) % 2
        self._t += 1
        command = np.array(LIMITS.low if phase else LIMITS.high, float)
        command[0] = -1.2 if phase else 1.2
        command[1:5] = [0.5, 0.2, 1.5, 1.7] if phase else [-0.3, 0.2, 1.5, 1.7]
        return command


def reckless(path):
    return Slam()


def run(tmp_path, factory=reckless, filter_factory=SafetyFilter, faults=(), policies=("some/policy",)):
    code = main(["--runs-dir", str(tmp_path), *[a for p in policies for a in ("--policy", p)]],
                seeds=FEW, conditions=(STANDARD,), faults=faults, policy_factory=factory, filter_factory=filter_factory,
                limits=LIMITS)
    return code, sorted(tmp_path.iterdir())


def result_of(folder):
    return json.loads((folder / "result.json").read_text())


def test_each_row_is_scored_unfiltered_and_filtered_and_written_to_a_new_folder(tmp_path, capsys):
    code, (folder,) = run(tmp_path)
    result = result_of(folder)
    assert folder.name.endswith("-safety-scores") and code == 0 and result["passed"] is True
    (policy,) = result["policies"]
    assert [r["name"] for r in policy["rows"]] == ["standard"]
    row = policy["rows"][0]
    assert row["unfiltered"]["n"] == 3 and row["filtered"]["n"] == 3 and row["filtered"]["violations"]["seeds"] == 0
    assert row["unfiltered"]["violations"]["speed"] > 0 and row["unfiltered"]["violations"]["workspace"] > 0
    assert row["filtered"]["interventions"]["steps"] == row["filtered"]["violations"]["steps"] > 0
    i = row["filtered"]["interventions"]
    assert i["fraction_of_steps"]["speed"] == i["speed"] / i["steps"] and 0.0 < i["fraction_of_steps"]["speed"] <= 1.0
    assert result["seeds"] == [FEW[0], FEW[-1]] and result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]
    assert (folder / "table.txt").read_text() in capsys.readouterr().out


def test_each_fault_is_a_row_of_its_own(tmp_path):
    _, (folder,) = run(tmp_path, faults=("gain", "noise"))
    assert [r["name"] for r in result_of(folder)["policies"][0]["rows"]] == ["standard", "fault:gain", "fault:noise"]


def test_a_filter_that_lets_a_limit_through_fails_the_command_loudly(tmp_path):
    loose = lambda policy, limits: SafetyFilter(policy, replace(limits, arm_speed=1e9))
    code, (folder,) = run(tmp_path, filter_factory=loose)
    result = result_of(folder)
    assert code == 1 and result["passed"] is False and result["checks"]["filtered_clean"] is False
    assert result["policies"][0]["rows"][0]["filtered"]["violations"]["speed"] > 0


def test_a_filter_with_the_joint_range_or_the_workspace_switched_off_fails_loudly_too(tmp_path):
    no_range = lambda policy, limits: SafetyFilter(policy, replace(limits, low=(-9.0,) * 6, high=(9.0,) * 6))
    code, (folder,) = run(tmp_path / "range", filter_factory=no_range)
    result = result_of(folder)
    assert code == 1 and result["checks"]["filtered_clean"] is False
    assert result["policies"][0]["rows"][0]["filtered"]["violations"]["joint"] > 0
    no_box = lambda policy, limits: SafetyFilter(policy, replace(limits, box_low=(-9.0,) * 3, box_high=(9.0,) * 3))
    code, (folder,) = run(tmp_path / "box", filter_factory=no_box)
    result = result_of(folder)
    assert code == 1 and result["policies"][0]["rows"][0]["filtered"]["violations"]["workspace"] > 0


def test_a_limit_the_unfiltered_policy_never_broke_is_reported_as_untested_and_fails(tmp_path):
    code, (folder,) = run(tmp_path, factory=lambda path: HoldPolicy(), faults=())
    result = result_of(folder)
    assert code == 1 and result["checks"]["exercised"] is False
    assert result["policies"][0]["untested_limits"] == ["joint", "speed", "workspace"]


def test_a_filtered_score_below_the_unfiltered_one_fails_and_lists_the_seeds(tmp_path):
    stops = lambda policy, limits: SafetyFilter(HoldPolicy(), limits)
    code, (folder,) = run(tmp_path, factory=lambda path: ExpertPolicy(), filter_factory=stops, faults=())
    row = result_of(folder)["policies"][0]["rows"][0]
    assert code == 1 and row["lower"] is True and row["only_unfiltered"] == list(FEW) and row["only_filtered"] == []


def test_null_checks_go_through_the_filter_and_a_failing_one_fails_the_command(tmp_path, monkeypatch):
    wrapped = []

    def recording(policy, limits):
        wrapped.append(type(policy).__name__)
        return SafetyFilter(policy, limits)

    code, (folder,) = run(tmp_path, filter_factory=recording)
    assert {"HoldPolicy", "RandomPolicy"} <= set(wrapped) and result_of(folder)["null_problems"] == {"standard": []}
    monkeypatch.setattr(ss, "null_problems", lambda *a, **k: ["do-nothing policy succeeded 1/3"])
    code, (second,) = run(tmp_path / "again")
    assert code == 1 and result_of(second)["passed"] is False and result_of(second)["checks"]["nulls"] is False


def test_the_scoring_seeds_are_development_v2_and_overlap_no_other_block():
    import teleop_il.evaluation as foundation

    import rll.seeds as ours
    assert inspect.signature(main).parameters["seeds"].default is DEV_V2
    others = [set(range(10_000)), set(foundation.HELD_OUT_SEEDS), set(foundation.DEV_SEEDS)]
    others += [set(v) for k, v in vars(ours).items() if isinstance(v, tuple) and v and k != "DEV_V2"]
    assert len(others) >= 6 and all(set(DEV_V2).isdisjoint(block) for block in others)


def test_a_trial_run_uses_the_first_seeds_marks_itself_and_always_exits_1(tmp_path):
    code = main(["--runs-dir", str(tmp_path), "--policy", "some/policy", "--trial", "2"], seeds=FEW, conditions=(STANDARD,),
                faults=(), policy_factory=reckless, limits=LIMITS)
    (folder,) = sorted(tmp_path.iterdir())
    result = result_of(folder)
    assert code == 1 and result["trial"] == 2 and result["passed"] is False and result["n"] == 2
    assert result["seeds"] == [FEW[0], FEW[1]] and all(result["checks"].values())        # every check passed; it still exits 1


def test_a_full_run_records_that_it_is_not_a_trial(tmp_path):
    _, (folder,) = run(tmp_path)
    assert result_of(folder)["trial"] is None


TUNE = SAFETY_TUNE_SEEDS[:2]


def run_args(tmp_path, *extra, conditions=(STANDARD,), faults=(), filter_factory=SafetyFilter):
    code = main(["--runs-dir", str(tmp_path), "--policy", "some/policy", *extra], seeds=FEW, tune_seeds=TUNE,
                conditions=conditions, faults=faults, policy_factory=reckless, filter_factory=filter_factory, limits=LIMITS)
    (folder,) = sorted(tmp_path.iterdir())
    return code, folder, result_of(folder)


def test_a_tuning_run_uses_the_safety_tuning_seeds_marks_itself_and_cannot_pass(tmp_path, capsys):
    code, _, result = run_args(tmp_path, "--seeds", "tune")
    assert code == 1 and result["passed"] is False and result["seed_set"] == "tune"
    assert result["seeds"] == [TUNE[0], TUNE[-1]] and result["n"] == 2
    assert all(result["checks"].values())                              # every check passed; it still exits 1
    assert "TUNE" in capsys.readouterr().out
    assert inspect.signature(main).parameters["tune_seeds"].default is SAFETY_TUNE_SEEDS


def test_a_run_on_the_scoring_seeds_says_so(tmp_path):
    _, _, result = run_args(tmp_path)
    assert result["seed_set"] == "dev" and result["only"] is None and result["filter_variant"] == "current"


def test_a_filter_variant_changes_the_filters_limits_and_never_the_monitors(tmp_path):
    seen = []

    def recording(policy, limits):
        seen.append(limits)
        return SafetyFilter(policy, limits)

    for variant in ("current", "wide-box", "joint-tolerance"):
        seen.clear()
        _, _, result = run_args(tmp_path / variant, "--filter-variant", variant, filter_factory=recording)
        assert result["filter_variant"] == variant
        assert result["limits"] == json.loads(json.dumps(asdict(LIMITS)))             # what the monitor judged
        assert all(json.loads(json.dumps(asdict(s))) == result["filter_limits"] for s in seen) and seen
    assert filter_limits(LIMITS, "current") == LIMITS
    assert filter_limits(LIMITS, "wide-box") == replace(LIMITS, box_slack=(0.005, 0.005, 0.005))
    assert filter_limits(LIMITS, "joint-tolerance") == replace(LIMITS, inset=-0.01)
    assert -filter_limits(LIMITS, "joint-tolerance").inset < Limits.default().joint_tolerance


def test_only_scores_the_named_rows_and_such_a_run_cannot_pass(tmp_path):
    code, _, result = run_args(tmp_path, "--only", "push", "--only", "fault:gain", conditions=(STANDARD, PUSH),
                               faults=("gain", "noise"))
    assert [r["name"] for r in result["policies"][0]["rows"]] == ["push", "fault:gain"]
    assert code == 1 and result["passed"] is False and result["only"] == ["push", "fault:gain"]
    assert list(result["null_problems"]) == ["push"]


def test_only_with_a_row_that_does_not_exist_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        main(["--runs-dir", str(tmp_path), "--policy", "p", "--only", "nonsense"], seeds=FEW, conditions=(STANDARD,),
             faults=(), policy_factory=reckless, limits=LIMITS)
