import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package

from scripts import horizon_verdict as hv


def make(tmp_path, name, left, middle, right, flags=(), block="tune", nulls=(), policy="ckpt20000"):
    folder = tmp_path / name
    folder.mkdir()
    rows = [{"tray": t, "n": 100, "successes": s} for t, s in (("left", left), ("middle", middle), ("right", right))]
    (folder / "result.json").write_text(json.dumps({"seed_block": block, "null_problems": list(nulls), "trays": rows,
                                                    "command": ["python", "score", *flags], "policy": policy}))
    return f"{name}={folder}"


def run(args, capsys):
    code = hv.main(args)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_candidate_needs_25_over_the_better_baseline(tmp_path, capsys):
    a = make(tmp_path, "a", 60, 60, 60)
    f = make(tmp_path, "f", 65, 65, 65)          # better baseline: 195
    ok = make(tmp_path, "b", 80, 70, 70, ("--n-action-steps", "50"))   # 220: +25
    low = make(tmp_path, "c", 80, 70, 69, ("--n-action-steps", "20"))  # +24
    code, out, _ = run([a, f, ok, low, "--baselines", "a,f"], capsys)
    assert code == 0
    lines = out.splitlines()
    assert any(l.startswith("b: +25") and l.endswith(": BETTER") for l in lines)
    assert any(l.startswith("c: +24") and l.endswith(": not better") for l in lines)
    assert "winner: b (n_action_steps 50)" in out


def test_a_tray_more_than_10_below_blocks_the_candidate(tmp_path, capsys):
    a = make(tmp_path, "a", 60, 60, 60)
    f = make(tmp_path, "f", 60, 60, 60)
    bad = make(tmp_path, "b", 100, 90, 49, ("--n-action-steps", "50"))   # +39 total, right -11
    code, out, _ = run([a, f, bad, "--baselines", "a,f"], capsys)
    assert code == 0 and "not better" in out and "no candidate qualifies" in out


def test_noise_warning_when_baselines_differ_by_more_than_10(tmp_path, capsys):
    a = make(tmp_path, "a", 50, 50, 50)
    f = make(tmp_path, "f", 60, 55, 56)          # 171 against 150: 21
    code, out, _ = run([a, f, "--baselines", "a,f"], capsys)
    assert code == 0 and "NOISE WARNING" in out


def test_tie_goes_to_the_larger_n_action_steps_and_ensemble_counts_as_one(tmp_path, capsys):
    a = make(tmp_path, "a", 50, 50, 50)
    f = make(tmp_path, "f", 50, 50, 50)
    big = make(tmp_path, "big", 70, 70, 70, ("--n-action-steps", "50"))
    small = make(tmp_path, "small", 70, 70, 70, ("--n-action-steps=10",))
    ens = make(tmp_path, "ens", 70, 70, 70, ("--temporal-ensemble", "0.01"))
    code, out, _ = run([a, f, big, small, ens, "--baselines", "a,f"], capsys)
    assert code == 0 and "winner: big (n_action_steps 50)" in out and "ens: n_action_steps 1" in out


def test_bad_inputs_are_one_fail_line(tmp_path, capsys):
    good = make(tmp_path, "a", 50, 50, 50)
    dev = make(tmp_path, "d", 50, 50, 50, block="dev")
    nulls = make(tmp_path, "n", 50, 50, 50, nulls=("do-nothing 1",))
    for args in ([good, dev, "--baselines", "a"], [good, nulls, "--baselines", "a"], [good], [good, "--baselines", "zzz"],
                 ["a=" + str(tmp_path / "none"), "--baselines", "a"], [good, good, "--baselines", "a"]):
        code, out, err = run(args, capsys)
        assert code == 1 and out == "" and err.startswith("FAIL: ") and len(err.splitlines()) == 1


def test_a_scoring_of_another_checkpoint_is_refused(tmp_path, capsys):
    a = make(tmp_path, "a", 50, 50, 50)
    f = make(tmp_path, "f", 50, 50, 50)
    other = make(tmp_path, "x", 90, 90, 90, ("--n-action-steps", "50"), policy="ckpt40000")
    code, out, err = run([a, f, other, "--baselines", "a,f"], capsys)
    assert code == 1 and out == "" and err.startswith("FAIL: ") and "same checkpoint" in err and len(err.splitlines()) == 1


def test_a_baseline_run_with_a_flag_is_refused(tmp_path, capsys):
    a = make(tmp_path, "a", 50, 50, 50, ("--n-action-steps", "50"))
    f = make(tmp_path, "f", 50, 50, 50)
    code, out, err = run([a, f, "--baselines", "a,f"], capsys)
    assert code == 1 and out == "" and "baseline a" in err and len(err.splitlines()) == 1
    e = make(tmp_path, "e", 50, 50, 50, ("--temporal-ensemble", "0.01"))
    code, _, err = run([e, f, "--baselines", "e,f"], capsys)
    assert code == 1 and "baseline e" in err
