"""A3: sequential comparison of two policies. Seams: `SequentialTest`, `decision_times`, the type-I check, `compare`."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rll import sequential as sq

ALPHA = sq.ALPHA


def _streams(a, b, trials, pairs, seed):
    rng = np.random.default_rng(seed)
    return rng.random((trials, pairs)) < a, rng.random((trials, pairs)) < b


def test_ties_carry_no_information():
    t = sq.SequentialTest()
    for _ in range(500):
        t.update(True, True)
        t.update(False, False)
    assert t.decision is None and t.discordant == 0 and t.pairs == 1000


def test_an_all_win_stream_decides_for_a_and_the_mirror_for_b():
    t = sq.SequentialTest()
    for n in range(1, 100):
        t.update(True, False)
        if t.decision:
            break
    assert t.decision == "A" and t.discordant == n
    u = sq.SequentialTest()
    for _ in range(100):
        u.update(False, True)
        if u.decision:
            break
    assert u.decision == "B"


def test_a_decision_is_final_and_later_pairs_do_not_change_it():
    t = sq.SequentialTest()
    while not t.decision:
        t.update(True, False)
    pairs = t.pairs
    for _ in range(50):
        t.update(False, True)
    assert t.decision == "A" and t.decided_at == pairs


def test_hand_worked_value_of_the_evidence():
    """Two A wins: e_A is the mean over lambda of (1+lambda)^2, worked out by hand for lambda 0.25, 0.5, 0.75."""
    t = sq.SequentialTest()
    t.update(True, False)
    t.update(True, False)
    expected = (1.25 ** 2 + 1.5 ** 2 + 1.75 ** 2) / 3
    assert t.evidence_a == pytest.approx(expected) and t.evidence_b == pytest.approx((0.75 ** 2 + 0.5 ** 2 + 0.25 ** 2) / 3)


def test_vectorised_decision_times_equal_the_loop():
    a, b = _streams(0.8, 0.6, 300, 60, 1)
    times, winners = sq.decision_times(a, b)
    for i in range(0, 300, 7):
        t = sq.SequentialTest()
        for x, y in zip(a[i], b[i], strict=True):
            t.update(bool(x), bool(y))
        assert (t.decided_at, t.decision) == ((None, None) if times[i] == 0 else (int(times[i]), winners[i]))


@pytest.mark.parametrize("p", [0.5, 0.9, 0.99])
def test_equal_policies_are_almost_never_declared_different(p):
    a, b = _streams(p, p, 10_000, 100, 2)
    _, winners = sq.decision_times(a, b)
    assert np.mean([w is not None for w in winners]) <= ALPHA


@pytest.mark.parametrize(("pa", "pb"), [(0.9, 0.7), (0.95, 0.5)])
def test_a_truly_better_policy_is_almost_never_declared_worse(pa, pb):
    a, b = _streams(pa, pb, 10_000, 100, 3)
    _, winners = sq.decision_times(a, b)
    assert np.mean([w == "B" for w in winners]) <= ALPHA
    assert np.mean([w == "A" for w in winners]) > 0.5            # and it usually does decide for A within 100 seeds


def test_a_naive_peeking_test_breaks_the_error_rate():
    """Negative control: a z-test on the discordant pairs repeated after every pair exceeds alpha, which is why the sequential test is needed."""
    a, b = _streams(0.5, 0.5, 4_000, 100, 4)
    x = np.where(a & ~b, 1, np.where(~a & b, -1, 0))
    n = np.cumsum(x != 0, axis=1)
    z = np.abs(np.cumsum(x, axis=1)) / np.sqrt(np.maximum(n, 1))
    assert np.mean((z > 1.96).any(axis=1)) > 2 * ALPHA


def test_invalid_settings_are_refused():
    with pytest.raises(ValueError):
        sq.SequentialTest(alpha=0)
    with pytest.raises(ValueError):
        sq.SequentialTest(alpha=1)
    with pytest.raises(ValueError):
        sq.SequentialTest(lambdas=(0.5, 1.0))


def test_compare_policies_reports_where_it_stopped():
    out = sq.compare_policies([True] * 50, [False] * 50)
    assert out["decision"] == "A" and out["pairs_used"] < 50 and out["pairs_total"] == 50
    out = sq.compare_policies([True] * 20, [True] * 20)
    assert out["decision"] is None and out["pairs_used"] == 20 and out["discordant"] == 0
    with pytest.raises(ValueError, match="length"):
        sq.compare_policies([True], [True, False])


def test_check_command_passes_and_says_what_it_measured(capsys, tmp_path):
    assert sq.main(["check", "--trials", "2000", "--runs", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "equal policies" in out and "wrong winner" in out
    assert len(list(tmp_path.iterdir())) == 1


def test_check_command_fails_for_a_test_that_is_too_eager(capsys, tmp_path, monkeypatch):
    """Negative control for the command: a test that declares far too early (threshold 0.15/alpha = 3, not 40) breaks the bound."""
    monkeypatch.setattr(sq, "THRESHOLD_FACTOR", 0.15)
    assert sq.main(["check", "--trials", "2000", "--runs", str(tmp_path)]) == 1
    assert "FAIL" in capsys.readouterr().out


def _results(path, a_rows, b_rows):
    path.mkdir(exist_ok=True)
    (path / "results.json").write_text(json.dumps({"seeds": [r["seed"] for r in a_rows], "policies": {"alpha": a_rows, "beta": b_rows}}))
    return path


def _rows(flags):
    return [{"seed": 100 + i, "success": f} for i, f in enumerate(flags)]


def test_compare_command_reads_a_results_file(tmp_path, capsys):
    folder = _results(tmp_path / "r", _rows([True] * 40), _rows([False] * 40))
    assert sq.main(["compare", str(folder), "alpha", "beta"]) == 0
    out = capsys.readouterr().out
    assert "alpha is better" in out and "pairs" in out
    folder = _results(tmp_path / "r2", _rows([True] * 10), _rows([True] * 10))
    assert sq.main(["compare", str(folder), "alpha", "beta"]) == 0
    assert "undecided" in capsys.readouterr().out


@pytest.mark.parametrize("case", ["missing_folder", "not_json", "null", "no_policies", "unknown_policy", "different_seeds", "bad_success", "empty", "list_entry"])
def test_compare_command_fails_loudly_on_bad_files(tmp_path, capsys, case):
    folder = tmp_path / "r"
    folder.mkdir()
    good = {"seeds": [100, 101], "policies": {"alpha": _rows([True, False]), "beta": _rows([False, True])}}
    if case == "missing_folder":
        folder = tmp_path / "nope"
    elif case == "not_json":
        (folder / "results.json").write_text("{oops")
    elif case == "null":
        (folder / "results.json").write_text("null")
    elif case == "no_policies":
        (folder / "results.json").write_text(json.dumps({"seeds": []}))
    elif case == "unknown_policy":
        (folder / "results.json").write_text(json.dumps({**good, "policies": {"alpha": good["policies"]["alpha"]}}))
    elif case == "different_seeds":
        good["policies"]["beta"] = [{"seed": 7, "success": True}, {"seed": 8, "success": False}]
        (folder / "results.json").write_text(json.dumps(good))
    elif case == "bad_success":
        good["policies"]["alpha"][0]["success"] = "yes"
        (folder / "results.json").write_text(json.dumps(good))
    elif case == "empty":
        (folder / "results.json").write_text(json.dumps({"seeds": [], "policies": {"alpha": [], "beta": []}}))
    elif case == "list_entry":
        good["policies"]["alpha"][0] = [1, 2]
        (folder / "results.json").write_text(json.dumps(good))
    code = sq.main(["compare", str(folder), "alpha", "beta"])
    out = capsys.readouterr().out
    assert code == 1 and "FAIL" in out and "Traceback" not in out


@pytest.mark.parametrize("args", [["--trials", "0"], ["--trials", "-5"]])
def test_check_refuses_a_bad_trial_count(tmp_path, capsys, args):
    """Review finding: --trials 0 divided by zero and --trials -5 raised from numpy."""
    code = sq.main(["check", *args, "--runs", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 1 and "FAIL" in out and "Traceback" not in out


def test_check_with_an_unwritable_runs_folder_fails_cleanly(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    code = sq.main(["check", "--trials", "100", "--runs", str(blocker / "runs")])
    assert code == 1 and "FAIL" in capsys.readouterr().out


def test_threshold_one_over_alpha_is_caught_by_the_check(tmp_path, capsys, monkeypatch):
    """Review finding: only a factor of 0.15 was tested. A factor of 1 (threshold 1/alpha, the usual mistake) declares about 6 percent of equal
    comparisons different and must fail the bound."""
    monkeypatch.setattr(sq, "THRESHOLD_FACTOR", 1.0)
    assert sq.main(["check", "--trials", "10000", "--runs", str(tmp_path)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_a_case_near_the_boundary_has_a_wrong_winner_rate_that_can_be_measured():
    """The wrong-winner clauses measured 0.0000 in both original cases, so they could not fail. A 0.6 against 0.5 case sits near the boundary."""
    assert (0.6, 0.5) in sq.BETTER_CASES


def test_deeply_nested_results_file_is_a_fail_not_a_recursion_error(tmp_path, capsys):
    (tmp_path / "results.json").write_text("[" * 100_000)
    assert sq.main(["compare", str(tmp_path), "alpha", "beta"]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "Traceback" not in out


def test_duplicate_seeds_and_self_comparison_are_refused(tmp_path, capsys):
    rows = _rows([True, False])
    rows[1]["seed"] = rows[0]["seed"]
    folder = _results(tmp_path / "dup", rows, _rows([False, True]))
    assert sq.main(["compare", str(folder), "alpha", "beta"]) == 1
    assert "twice" in capsys.readouterr().out
    folder = _results(tmp_path / "same", _rows([True, False]), _rows([False, True]))
    assert sq.main(["compare", str(folder), "alpha", "alpha"]) == 1
    assert "itself" in capsys.readouterr().out


def test_the_files_seed_list_must_match_the_episodes(tmp_path, capsys):
    """Review finding: the top-level 'seeds' list was never read. It is the independent record of which seeds the run used."""
    folder = _results(tmp_path / "r", _rows([True, False]), _rows([False, True]))
    data = json.loads((folder / "results.json").read_text())
    data["seeds"] = [100, 999]
    (folder / "results.json").write_text(json.dumps(data))
    assert sq.main(["compare", str(folder), "alpha", "beta"]) == 1
    assert "seeds" in capsys.readouterr().out
    del data["seeds"]
    (folder / "results.json").write_text(json.dumps(data))
    assert sq.main(["compare", str(folder), "alpha", "beta"]) == 1
