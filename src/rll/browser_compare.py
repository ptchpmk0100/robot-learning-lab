"""`python -m rll.browser_parity compare FIXTURES RESULT`: the O2 check. The browser's results (a headless Chrome run of the
page, `web/check/run_browser.mjs`) must equal what Python's own rollout of the same policy gave.

Per seed, for the policy on ten development seeds: success flag identical, same number of control steps, final cube height
and lift height within 5 mm (the C++ parity bar). Success is what the page read from the simulator state; this script never
reads a log or a status line. Null policies run in the browser on all hundred development seeds: do-nothing lifts 0, random
lifts at most 2 (the harness's frozen limits), and every seed's flag and step count equal Python's (do-nothing also its
heights; random-action episodes are chaotic, noise grows to centimetres, so heights are not gated there).

Fields the page reports are compared with sources it does not control: the start position it echoes with the fixture's
episodes, the SHA-256 of the policy file it loaded with the fixture's copy, the engine version with the Python wheel's.
A malformed or missing file prints FAIL and exits 1, never a traceback. Exit 0 only if nothing differs.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from teleop_il.evaluation import NULL_HOLD_MAX_SUCCESSES, NULL_RANDOM_MAX_SUCCESSES

HEIGHT_TOLERANCE_M = 0.005


class CheckError(Exception):
    """A file is missing or malformed: reported as FAIL."""


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except OSError as e:
        raise CheckError(f"cannot read {path}: {e.strerror or e}") from e
    except ValueError as e:
        raise CheckError(f"{path.name} is not valid JSON: {e}") from e


def _dict(obj, what: str) -> dict:
    if not isinstance(obj, dict):
        raise CheckError(f"{what} is not an object")
    return obj


def _number(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise CheckError(f"{what} is not a finite number: {v!r}")
    return float(v)


def _rows(obj, key: str, what: str, with_start: bool) -> list[dict]:
    rows = _dict(obj, what).get(key)
    if not isinstance(rows, list):
        raise CheckError(f"{what} has no list '{key}'")
    out = []
    for i, r in enumerate(rows):
        here = f"{what} {key}[{i}]"
        r = _dict(r, here)
        for field in ("seed", "steps"):
            if isinstance(r.get(field), bool) or not isinstance(r.get(field), int):
                raise CheckError(f"{here}.{field} is not an integer: {r.get(field)!r}")
        if not isinstance(r.get("success"), bool):
            raise CheckError(f"{here}.success is not true or false: {r.get('success')!r}")
        for field in ("cube_z", "lift_height", *(("x", "y") if with_start else ())):
            _number(r.get(field), f"{here}.{field}")
        out.append(r)
    return out


def _by_seed(rows: list[dict], label: str, expected: dict[int, dict], problems: list[str]) -> dict[int, dict]:
    seen: dict[int, dict] = {}
    for r in rows:
        if r["seed"] in seen:
            problems.append(f"{label}: seed {r['seed']} appears twice")
        elif r["seed"] not in expected:
            problems.append(f"{label}: seed {r['seed']} not expected")
        else:
            seen[r["seed"]] = r
    for seed in expected:
        if seed not in seen:
            problems.append(f"{label}: seed {seed} missing")
    return seen


def compare_report(fixtures: Path, result: Path) -> tuple[list[str], list[str]]:
    fixtures, result = Path(fixtures), Path(result)
    meta = _dict(_load(fixtures / "run.json"), "run.json")
    try:
        want_sha, want_engine = meta["policy"]["sha256"], meta["mujoco"]
    except (KeyError, TypeError) as e:
        raise CheckError(f"run.json lacks policy.sha256 or mujoco ({e})") from e
    episodes_file = _dict(_load(fixtures / "episodes.json"), "episodes.json")
    starts = {}
    for key, name in (("policy", "episodes"), ("hold", "null_episodes"), ("random", "null_episodes")):
        rows = episodes_file.get(name)
        if not isinstance(rows, list):
            raise CheckError(f"episodes.json has no list '{name}'")
        starts[key] = {}
        for i, r in enumerate(rows):
            r = _dict(r, f"episodes.json {name}[{i}]")
            seed = r.get("seed")
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise CheckError(f"episodes.json {name}[{i}].seed is not an integer: {seed!r}")
            starts[key][seed] = (_number(r.get("x"), f"{name}[{i}].x"), _number(r.get("y"), f"{name}[{i}].y"))
    expected = {key: {r["seed"]: r for r in _rows(_load(fixtures / f"python_{key}.json"), "episodes", f"python_{key}.json", False)}
                for key in ("policy", "hold", "random")}
    for key in ("policy", "hold", "random"):
        lacking = sorted(set(expected[key]) - set(starts[key]))
        if lacking:
            raise CheckError(f"python_{key}.json has seeds {lacking[:5]} that episodes.json has no start position for")
    got_file = _dict(_load(result / "results.json"), "results.json")
    runs = _dict(got_file.get("runs"), "results.json runs")
    problems: list[str] = []
    if got_file.get("fault") is not None:
        problems.append(f"the results were produced with an injected test fault ({got_file.get('fault')!r}), not a real run")
    if got_file.get("policy_sha256") != want_sha:
        problems.append(f"the page loaded a policy with sha256 {got_file.get('policy_sha256')!r}, the fixture's is {want_sha!r}")
    if got_file.get("engine_version") != want_engine:
        problems.append(f"the page ran MuJoCo engine {got_file.get('engine_version')!r}, the Python wheel is {want_engine!r}")
    summary = []
    for key in ("policy", "hold", "random"):
        label = {"policy": "policy", "hold": "do-nothing", "random": "random"}[key]
        rows = _rows(runs, key, "results.json runs", True)
        got = _by_seed(rows, f"{label} (browser)", expected[key], problems)
        flags = steps = 0
        gap = 0.0
        for seed, want in expected[key].items():
            r = got.get(seed)
            if r is None:
                continue
            if (r["x"], r["y"]) != starts[key][seed]:
                problems.append(f"{label} seed {seed}: the page started the cube at {(r['x'], r['y'])}, the fixture says {starts[key][seed]}")
            if r["success"] == want["success"]:
                flags += 1
            else:
                problems.append(f"{label} seed {seed}: success {r['success']} in the browser, {want['success']} in Python")
            if r["steps"] == want["steps"]:
                steps += 1
            else:
                problems.append(f"{label} seed {seed}: {r['steps']} steps in the browser, {want['steps']} in Python")
            if key != "random":
                for field in ("cube_z", "lift_height"):
                    d = abs(r[field] - want[field])
                    gap = max(gap, d)
                    if d > HEIGHT_TOLERANCE_M:
                        problems.append(f"{label} seed {seed}: {field} differs by {d:.4g} m (allowed {HEIGHT_TOLERANCE_M})")
        n = len(expected[key])
        lifted = sum(r["success"] for r in rows)
        height = "heights not gated (chaotic)" if key == "random" else f"max height gap {gap:.2e} m"
        summary.append(f"{label}: {flags}/{n} success flags equal, {steps}/{n} step counts equal, {height}, browser lifted {lifted}/{len(rows)}")
        allowed = {"policy": None, "hold": NULL_HOLD_MAX_SUCCESSES, "random": NULL_RANDOM_MAX_SUCCESSES}[key]
        if allowed is not None and lifted > allowed:
            problems.append(f"browser {label} policy lifted {lifted}/{len(rows)} (allowed {allowed})")
    return problems, summary


def compare(fixtures: Path, result: Path) -> list[str]:
    return compare_report(fixtures, result)[0]


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m rll.browser_parity compare FIXTURE_FOLDER RESULT_FOLDER")
        return 2
    try:
        problems, summary = compare_report(Path(argv[0]), Path(argv[1]))
    except CheckError as e:
        print(f"FAIL: {e}")
        return 1
    for line in summary:
        print(line)
    if problems:
        print("FAIL: " + "; ".join(problems[:20]) + (f" (and {len(problems) - 20} more)" if len(problems) > 20 else ""))
        return 1
    print("PASS: the browser equals Python on every seed, and the null checks hold")
    return 0
