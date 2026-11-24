"""O2 T4: `rll.browser_parity compare` (seam S1) on hand-built fixture and result folders. One test per agreed clause."""
from __future__ import annotations

import copy
import json
import subprocess
import sys

import pytest

from rll import browser_compare as bc

SEEDS = [20000, 20001, 20002]
SHA = "ab" * 32


def _outcome(seed, success=True, steps=120, cube_z=0.09, lift=0.07):
    return {"seed": seed, "success": success, "steps": steps, "cube_z": cube_z, "lift_height": lift}


def _write(folder, name, obj):
    (folder / name).write_text(obj if isinstance(obj, str) else json.dumps(obj))


@pytest.fixture
def fixture_folder(tmp_path):
    f = tmp_path / "fixtures"
    f.mkdir()
    eps = [{"seed": s, "x": 0.2 + i / 100, "y": -0.1 + i / 100} for i, s in enumerate(SEEDS)]
    _write(f, "episodes.json", {"constants": {}, "episodes": eps, "null_episodes": eps})
    _write(f, "python_policy.json", {"episodes": [_outcome(s) for s in SEEDS]})
    _write(f, "python_hold.json", {"episodes": [_outcome(s, False, 300, 0.02, 0.02) for s in SEEDS]})
    _write(f, "python_random.json", {"episodes": [_outcome(s, False, 300, 0.02, 0.02) for s in SEEDS]})
    _write(f, "run.json", {"policy": {"sha256": SHA}, "mujoco": "4.0.1"})
    return f


def _rows(fixture_folder, name):
    eps = {e["seed"]: e for e in json.loads((fixture_folder / "episodes.json").read_text())["episodes"]}
    return [dict(o, x=eps[o["seed"]]["x"], y=eps[o["seed"]]["y"])
            for o in json.loads((fixture_folder / name).read_text())["episodes"]]


@pytest.fixture
def results(fixture_folder):
    return {"driver": "test", "browser": "HeadlessChrome/0", "engine_version": "4.0.1", "policy_sha256": SHA, "fault": None,
            "runs": {"policy": _rows(fixture_folder, "python_policy.json"), "hold": _rows(fixture_folder, "python_hold.json"),
                     "random": _rows(fixture_folder, "python_random.json")}}


def _check(tmp_path, fixture_folder, results):
    out = tmp_path / "result"
    out.mkdir(exist_ok=True)
    _write(out, "results.json", results)
    return bc.compare(fixture_folder, out)


def test_compare_all_equal_passes(tmp_path, fixture_folder, results):
    assert _check(tmp_path, fixture_folder, results) == []


def test_compare_flag_differs_fails(tmp_path, fixture_folder, results):
    results["runs"]["policy"][1]["success"] = False
    problems = _check(tmp_path, fixture_folder, results)
    assert any("20001" in p and "success" in p for p in problems)


def test_compare_height_over_5mm_fails(tmp_path, fixture_folder, results):
    results["runs"]["policy"][0]["cube_z"] += 0.0051
    assert any("20000" in p and "cube_z" in p for p in _check(tmp_path, fixture_folder, results))


def test_compare_height_just_under_5mm_passes(tmp_path, fixture_folder, results):
    results["runs"]["policy"][0]["cube_z"] += 0.0049
    results["runs"]["policy"][0]["lift_height"] -= 0.0049
    assert _check(tmp_path, fixture_folder, results) == []


def test_compare_step_count_differs_fails(tmp_path, fixture_folder, results):
    results["runs"]["policy"][2]["steps"] += 1
    assert any("20002" in p and "steps" in p for p in _check(tmp_path, fixture_folder, results))


def test_compare_missing_seed_fails(tmp_path, fixture_folder, results):
    del results["runs"]["policy"][1]
    assert any("20001" in p and "missing" in p for p in _check(tmp_path, fixture_folder, results))


def test_compare_extra_seed_fails(tmp_path, fixture_folder, results):
    results["runs"]["policy"].append(dict(results["runs"]["policy"][0], seed=20099))
    assert any("20099" in p for p in _check(tmp_path, fixture_folder, results))


def test_compare_duplicate_seed_fails(tmp_path, fixture_folder, results):
    results["runs"]["policy"].append(copy.deepcopy(results["runs"]["policy"][0]))
    assert any("20000" in p and "twice" in p for p in _check(tmp_path, fixture_folder, results))


def test_compare_start_position_echo_must_match(tmp_path, fixture_folder, results):
    results["runs"]["policy"][0]["x"] += 1e-9
    assert any("20000" in p and "start" in p for p in _check(tmp_path, fixture_folder, results))


def test_compare_policy_file_hash_must_match(tmp_path, fixture_folder, results):
    results["policy_sha256"] = "cd" * 32
    assert any("sha256" in p for p in _check(tmp_path, fixture_folder, results))


def test_compare_engine_version_must_match(tmp_path, fixture_folder, results):
    results["engine_version"] = "3.9.0"
    assert any("engine" in p for p in _check(tmp_path, fixture_folder, results))


def test_compare_null_check_fails_when_do_nothing_lifts(tmp_path, fixture_folder, results):
    for r in results["runs"]["hold"]:
        r["success"] = True
    problems = _check(tmp_path, fixture_folder, results)
    assert any("do-nothing" in p and "lifted 3" in p for p in problems)


def test_compare_null_check_random_over_2_fails(tmp_path, fixture_folder, results):
    for r in results["runs"]["random"]:
        r["success"] = True
    assert any("random" in p and "lifted 3" in p for p in _check(tmp_path, fixture_folder, results))


def test_compare_null_rows_must_also_equal_python(tmp_path, fixture_folder, results):
    results["runs"]["hold"][0]["steps"] = 299
    assert any("do-nothing" in p and "20000" in p and "steps" in p for p in _check(tmp_path, fixture_folder, results))


def test_compare_random_heights_are_not_gated(tmp_path, fixture_folder, results):
    """Random-action episodes are chaotic (noise grows to centimetres), so only flag and step count are compared there."""
    results["runs"]["random"][0]["cube_z"] += 0.03
    assert _check(tmp_path, fixture_folder, results) == []


MALFORMED = {
    "not json": "{not json",
    "null": "null",
    "list": "[]",
    "null runs": {"runs": None},
    "null entry": "ENTRY_NULL",
    "missing field": "FIELD_MISSING",
    "success as text": "SUCCESS_TEXT",
    "height as null": "HEIGHT_NULL",
    "height not finite": "HEIGHT_NAN",
    "runs missing policy": "NO_POLICY",
}


def _malform(kind, results):
    if kind == "ENTRY_NULL":
        results["runs"]["policy"][0] = None
    elif kind == "FIELD_MISSING":
        del results["runs"]["policy"][0]["steps"]
    elif kind == "SUCCESS_TEXT":
        results["runs"]["policy"][0]["success"] = "true"
    elif kind == "HEIGHT_NULL":
        results["runs"]["policy"][0]["cube_z"] = None
    elif kind == "HEIGHT_NAN":
        results["runs"]["policy"][0]["cube_z"] = float("nan")
    elif kind == "NO_POLICY":
        del results["runs"]["policy"]
    return results


@pytest.mark.parametrize("name", list(MALFORMED))
def test_compare_malformed_results(tmp_path, fixture_folder, results, name, capsys):
    spec = MALFORMED[name]
    out = tmp_path / "result"
    out.mkdir()
    if isinstance(spec, dict) or spec.startswith(("{", "null", "[")):
        payload = spec
    else:
        payload = _malform(spec, results)
    _write(out, "results.json", payload)
    code = bc.main([str(fixture_folder), str(out)])
    text = capsys.readouterr().out
    assert code == 1 and "FAIL" in text and "Traceback" not in text


@pytest.mark.parametrize("victim", ["episodes.json", "python_policy.json", "python_hold.json", "python_random.json", "run.json"])
def test_compare_malformed_fixture_file(tmp_path, fixture_folder, results, victim, capsys):
    (fixture_folder / victim).write_text("null")
    out = tmp_path / "result"
    out.mkdir()
    _write(out, "results.json", results)
    code = bc.main([str(fixture_folder), str(out)])
    text = capsys.readouterr().out
    assert code == 1 and "FAIL" in text and "Traceback" not in text


def test_compare_missing_folder(tmp_path, fixture_folder, capsys):
    assert bc.main([str(fixture_folder), str(tmp_path / "nope")]) == 1
    assert bc.main([str(tmp_path / "nope"), str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "Traceback" not in out


def test_compare_command_line_exit_codes(tmp_path, fixture_folder, results):
    out = tmp_path / "result"
    out.mkdir()
    _write(out, "results.json", results)
    run = [sys.executable, "-m", "rll.browser_parity", "compare", str(fixture_folder), str(out)]
    good = subprocess.run(run, check=False, capture_output=True, text=True)
    assert good.returncode == 0 and "PASS" in good.stdout
    results["runs"]["policy"][0]["success"] = False
    _write(out, "results.json", results)
    bad = subprocess.run(run, check=False, capture_output=True, text=True)
    assert bad.returncode == 1 and "FAIL" in bad.stdout and "Traceback" not in bad.stderr


def test_compare_episode_seed_not_an_integer(tmp_path, fixture_folder, results, capsys):
    """Review finding: a list as a seed in episodes.json was used as a dict key and crashed with TypeError."""
    eps = json.loads((fixture_folder / "episodes.json").read_text())
    eps["episodes"][0]["seed"] = [1]
    _write(fixture_folder, "episodes.json", eps)
    out = tmp_path / "result"
    out.mkdir()
    _write(out, "results.json", results)
    code = bc.main([str(fixture_folder), str(out)])
    text = capsys.readouterr().out
    assert code == 1 and "FAIL" in text and "seed" in text and "Traceback" not in text


def test_compare_python_seed_without_a_start_position(tmp_path, fixture_folder, results, capsys):
    """Review finding: a seed in python_policy.json that episodes.json lacks raised KeyError."""
    eps = json.loads((fixture_folder / "episodes.json").read_text())
    eps["episodes"] = eps["episodes"][1:]
    _write(fixture_folder, "episodes.json", eps)
    out = tmp_path / "result"
    out.mkdir()
    _write(out, "results.json", results)
    code = bc.main([str(fixture_folder), str(out)])
    text = capsys.readouterr().out
    assert code == 1 and "FAIL" in text and "20000" in text and "Traceback" not in text


def test_compare_refuses_results_made_with_an_injected_fault(tmp_path, fixture_folder, results):
    """Review finding: `fault` was never read, so clean-looking data from a fault run could pass."""
    results["fault"] = "stale-command"
    assert any("fault" in p for p in _check(tmp_path, fixture_folder, results))
