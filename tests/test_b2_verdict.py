"""S5: the verdict command applies the pass rule fixed before any retrained number existed (G1, Q9 and Q12): on the mean
of the three training seeds, every condition whose baseline is under 90 of 100 must reach 90, `standard` may lose at
most 3, and the null checks must pass."""
import json

from rll.b2_verdict import main


def _result(tmp_path, name, scores, passed=True, *, seeds=(40000, 40099), n=100):
    """scores: {condition: [seed0, seed1, seed2]} out of 100, in the shape rll.policy_scores writes."""
    policies = [{"path": f"p{i}", "conditions": [{"name": c, "final": {}, "n": n, "successes": scores[c][i],
                                                 "null_problems": []} for c in scores]} for i in range(3)]
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"seeds": list(seeds), "n": n, "policies": policies, "passed": passed}))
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


GOOD = {"standard": [100] * 3, "size": [95] * 3, "start_pose": [97, 89, 94]}


def _verdict(tmp_path, new_path):
    return main([_result(tmp_path, "base", BASE), new_path, "--runs-dir", str(tmp_path / "r")])


def test_a_missing_file_is_an_input_error(tmp_path):
    assert _verdict(tmp_path, str(tmp_path / "no-such-file.json")) == 2


def test_a_file_that_is_not_json_is_an_input_error(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("not json {")
    assert _verdict(tmp_path, str(bad)) == 2


def test_a_file_without_the_result_keys_is_an_input_error(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"policies": [{"path": "p"}] * 3, "passed": True}))      # no conditions, no seeds
    assert _verdict(tmp_path, str(bad)) == 2


def test_scores_without_a_standard_row_are_an_input_error_not_a_silent_pass(tmp_path):
    no_standard = {k: v for k, v in GOOD.items() if k != "standard"}
    base = _result(tmp_path, "base2", {k: v for k, v in BASE.items() if k != "standard"})
    assert main([base, _result(tmp_path, "new2", no_standard), "--runs-dir", str(tmp_path / "r")]) == 2


def test_scores_on_different_seeds_are_an_input_error(tmp_path):
    assert _verdict(tmp_path, _result(tmp_path, "new", GOOD, seeds=(20000, 20099))) == 2


def test_scores_with_a_different_number_of_episodes_are_an_input_error(tmp_path):
    assert _verdict(tmp_path, _result(tmp_path, "new", GOOD, n=50)) == 2
