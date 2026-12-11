"""P5-07 (D1): execution settings chosen by the rule written before the run, on P5_TUNE_SEEDS only; a trial always fails."""
import json

import pytest

import rll.exec_choice as ec
from rll.exec_choice import choose, main
from rll.seeds import DEV_V2, HELD_OUT_V2, HELD_OUT_V3, P5_TUNE_SEEDS


@pytest.fixture(autouse=True)
def no_real_null_checks(monkeypatch):
    """The real null checks cost 200 push episodes; their seeds are recorded instead."""
    calls = []
    monkeypatch.setattr(ec, "null_problems", lambda env, seeds: calls.append((env.condition.name, tuple(seeds))) or [])
    return calls


def test_the_rule_takes_the_largest_mean_and_breaks_ties_toward_the_smaller_value():
    assert choose({5: [90, 80], 10: [95, 85], 14: [95, 85]}) == 10          # 90 vs 90: the smaller s
    assert choose({0.01: [50], 0.1: [60]}) == 0.1
    assert choose({3: [1, 2], 1: [2, 1]}) == 1


def test_the_tuning_block_is_below_10000_and_shares_nothing_with_a_scoring_block():
    assert ec.TUNE_SEEDS == P5_TUNE_SEEDS and max(P5_TUNE_SEEDS) < 10_000
    for block in (DEV_V2, HELD_OUT_V2, HELD_OUT_V3, tuple(range(10_000, 10_100)), tuple(range(20_000, 20_100))):
        assert not set(P5_TUNE_SEEDS) & set(block)


def fake_scorer(table):
    """lifts per (path, mode, s, m, beta) from a dict, recording the seeds each call used."""
    seen = []

    def score(path, mode, s, m, beta, seeds):
        seen.append((mode, s, m, beta, tuple(seeds)))
        return table(path, mode, s, m, beta)
    return score, seen


def lifts(path, mode, s, m, beta):
    if mode == "naive":
        return {5: 70, 8: 80, 10: 80, 12: 60}.get(s, 50)
    if mode == "ensemble":
        return 90 if m == 0.1 else 85
    return {8: 95, 10: 95}.get(s, 80) if beta == 5.0 else 70


def run(tmp_path, *extra, flow=True):
    score, seen = fake_scorer(lifts)
    code = main(["--runs-dir", str(tmp_path), "--policy", "a", "--policy", "b", *extra], scorer=score,
                has_rtc=lambda path: flow, loader=lambda path: None)
    return code, seen, sorted(tmp_path.iterdir()) if tmp_path.exists() else []


def test_a_full_choice_writes_choice_json_and_exits_0(tmp_path):
    code, seen, (folder,) = run(tmp_path, "--s", "5", "--s", "8", "--s", "10", "--s", "12")
    assert code == 0 and folder.name.endswith("-exec-choice")
    choice = json.loads((folder / "choice.json").read_text())
    assert choice["s"] == 8 and choice["m"] == 0.1 and choice["beta"] == 5.0 and choice["trial"] is None
    assert choice["s_chosen_by"] == "rtc" and choice["delay_ms"] == 200 and choice["scene"] == "push"
    assert all(seeds == P5_TUNE_SEEDS for *_, seeds in seen)
    assert choice["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]


def test_without_a_flow_policy_s_is_chosen_on_naive_and_beta_is_not_chosen(tmp_path):
    code, seen, (folder,) = run(tmp_path, "--s", "5", "--s", "8", "--s", "10", flow=False)
    choice = json.loads((folder / "choice.json").read_text())
    assert code == 0 and choice["s"] == 8 and choice["s_chosen_by"] == "naive" and choice["beta"] is None
    assert not any(mode == "rtc" for mode, *_ in seen)


def test_a_trial_uses_the_first_n_tuning_seeds_is_marked_and_always_exits_1(tmp_path):
    code, seen, (folder,) = run(tmp_path, "--trial", "3")
    choice = json.loads((folder / "choice.json").read_text())
    assert code == 1 and choice["trial"] == 3 and all(seeds == P5_TUNE_SEEDS[:3] for *_, seeds in seen)


def test_settings_that_do_not_fit_200_ms_print_fail_and_exit_1_before_any_run(tmp_path, capsys):
    for bad in (["--s", "4"], ["--s", "17"], ["--trial", "0"], ["--trial", "-2"]):
        code, seen, folders = run(tmp_path, *bad)       # 4 is not above 200 ms (4 steps); 17 + 4 outlasts 20
        assert code == 1 and not seen and not folders and "FAIL" in capsys.readouterr().out


@pytest.mark.parametrize("content", [None, "[1, 2]", "{not json", '{"m": "x"}', '{"design": "flow", "m": 0.01}'])
def test_a_malformed_policy_folder_prints_fail_and_exits_1_without_a_traceback(tmp_path, capsys, content):
    folder = tmp_path / "policy"
    folder.mkdir()
    if content is not None:
        (folder / "run.json").write_text(content)
    score, seen = fake_scorer(lifts)
    code = main(["--runs-dir", str(tmp_path / "runs"), "--policy", str(folder), "--s", "8"], scorer=score)
    out = capsys.readouterr().out
    assert code == 1 and "FAIL" in out and str(folder) in out and not seen and not (tmp_path / "runs").exists()

def test_the_null_checks_run_on_push_over_the_seeds_used_and_a_failure_exits_1(tmp_path, monkeypatch,
                                                                              no_real_null_checks):
    run(tmp_path / "a", "--s", "8")
    assert no_real_null_checks == [("push", P5_TUNE_SEEDS)]
    monkeypatch.setattr(ec, "null_problems", lambda env, seeds: ["do-nothing policy succeeded 1/100"])
    code, _, (folder,) = run(tmp_path / "b", "--s", "8")
    assert code == 1 and json.loads((folder / "choice.json").read_text())["null_problems"]
