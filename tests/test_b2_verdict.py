"""S5: the verdict command applies the pass rule fixed before any retrained number existed (G1, Q9 and Q12): on the mean
of the three training seeds, every condition whose baseline is under 90 of 100 must reach 90, `standard` may lose at
most 3, and the null checks must pass."""
import json

from rll.b2_verdict import main

NAMES = ["standard", "size", "start_pose"]


def _result(tmp_path, name, scores, passed=True):
    """scores: {condition: [seed0, seed1, seed2]} out of 100."""
    policies = [{"path": f"p{i}", "conditions": [{"name": c, "n": 100, "successes": scores[c][i], "null_problems": []}
                                                 for c in NAMES]} for i in range(3)]
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"policies": policies, "passed": passed}))
    return str(path)


BASE = {"standard": [100, 100, 100], "size": [85, 91, 76], "start_pose": [97, 89, 94]}


def _run(tmp_path, new, passed=True):
    return main([_result(tmp_path, "base", BASE), _result(tmp_path, "new", new, passed), "--runs-dir", str(tmp_path / "r")])


def test_the_rule_holds_when_the_binding_condition_reaches_90_on_the_mean_and_standard_holds(tmp_path, capsys):
    assert _run(tmp_path, {"standard": [100, 99, 100], "size": [95, 91, 88], "start_pose": [97, 89, 94]}) == 0
    out = capsys.readouterr().out
    assert "size" in out and "PASS" in out
    (folder,) = (tmp_path / "r").iterdir()
    assert folder.name.endswith("-b2-verdict") and json.loads((folder / "result.json").read_text())["passed"] is True


def test_the_rule_fails_when_the_binding_condition_stays_under_90_on_the_mean(tmp_path, capsys):
    assert _run(tmp_path, {"standard": [100, 100, 100], "size": [90, 88, 86], "start_pose": [97, 89, 94]}) == 10
    out = capsys.readouterr().out
    assert "FAIL" in out and "size: mean 88.0 is under 90" in out


def test_the_rule_fails_when_standard_loses_more_than_3_points(tmp_path):
    assert _run(tmp_path, {"standard": [96, 96, 96], "size": [95, 95, 95], "start_pose": [97, 89, 94]}) == 10


def test_the_rule_fails_when_a_null_check_failed_in_the_new_scores(tmp_path):
    assert _run(tmp_path, {"standard": [100] * 3, "size": [95] * 3, "start_pose": [97, 89, 94]}, passed=False) == 10


def test_per_seed_minima_are_printed_even_for_conditions_the_rule_does_not_bind(tmp_path, capsys):
    _run(tmp_path, {"standard": [100] * 3, "size": [95] * 3, "start_pose": [80, 97, 99]})
    out = capsys.readouterr().out
    assert "start_pose" in out and "min 80" in out


def test_inputs_that_do_not_match_are_an_input_error_not_a_verdict(tmp_path):
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"policies": [{"path": "p", "conditions": []}], "passed": True}))
    assert main([_result(tmp_path, "base", BASE), str(other), "--runs-dir", str(tmp_path / "r")]) == 2
