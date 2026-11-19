"""`python -m rll.ros2_parity`: the I1 check. The ROS 2 graph (simulator bridge and policy node in lock step, one launch
command) must reach the same outcome as the vendor C++ rollout on every seed.

For the trained state policy and for the two null policies (do-nothing, random) it runs, on the same scene, episodes,
controller model and parameter files, (1) the vendor `policy_v2_rollout` and (2) `ros2 launch rll_ros2 lockstep.launch.py`,
then compares the two results files seed by seed: success flag identical, final cube height within 1e-6 m, same number of
steps. Success is read from the simulator state (the results are the bridge's own `Rollout`), never from a log.
Exit 0 only if every seed is equal for every policy, the ROS do-nothing policy lifts 0 and the ROS random policy at most 2
(the harness's frozen limits). A missing, extra, duplicated or late seed, a failed launch or a timeout is a failure.
Each run writes a new folder under runs/ (vendor and ROS inputs, results, launch logs, result.json).

    env -u PYTHONPATH uv run python -m rll.ros2_parity [--n 100] [--policy DIR] [--fault stale-command|drop-command]

Seeds: the development block of teleop_il (20000-20099); the held-out block is never touched (this is a parity check, not
a score). `--fault` makes the policy node misbehave on purpose, to show that the check fails.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from teleop_il.evaluation import (
    DEV_SEEDS,
    NULL_HOLD_MAX_SUCCESSES,
    NULL_RANDOM_MAX_SUCCESSES,
)

from rll import ros2_workspace as ws
from rll.run_folder import new_run_folder

PARITY_SEEDS: tuple[int, ...] = tuple(DEV_SEEDS)
HEIGHT_TOLERANCE_M = 1e-6


@dataclass(frozen=True)
class Row:
    seed: int
    success: bool
    cube_z: float
    lift: float
    steps: int


@dataclass(frozen=True)
class Comparison:
    problems: list[str]
    equal: int
    n: int
    max_height_gap: float


FAULTS = ("none", "drop-command", "stale-command", "wrong-step", "duplicate-command")


class ResultsError(ValueError):
    """A results file that cannot be read (for example cut short when the run was killed)."""


def read_results(path) -> list[Row]:
    """A results file of the vendor rollout (and of the bridge): per line `seed success cube_z lift steps`."""
    rows = []
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        try:
            seed, success, cube_z, lift, steps = line.split()
            rows.append(Row(int(seed), success == "1", float(cube_z), float(lift), int(steps)))
        except ValueError:
            raise ResultsError(f"{path}: line {number} is not `seed success cube_z lift steps`: {line!r}") from None
    return rows


def seed_problems(rows: list[Row], wanted, side: str) -> list[str]:
    """The results must hold exactly the requested seeds, in the requested order (else '100 of 100' could shrink)."""
    got = [r.seed for r in rows]
    if got == list(wanted):
        return []
    missing, extra = sorted(set(wanted) - set(got)), sorted(set(got) - set(wanted))
    detail = f"missing {missing[:5]}, extra {extra[:5]}" if missing or extra else "the same seeds in another order or repeated"
    return [f"the {side} results are not exactly the {len(wanted)} requested seeds in order ({detail})"]


def status_problems(results_path) -> list[str]:
    """The bridge writes `<results>.status`: `ok` after the last episode, else `error: <reason>`; anything else fails."""
    status = Path(str(results_path) + ".status")
    if not status.exists():
        return ["the bridge wrote no status (it did not finish cleanly)"]
    text = status.read_text().strip()
    return [] if text == "ok" else [f"the bridge did not finish cleanly: {text or 'empty status'}"]


def compare_results(vendor: list[Row], ros: list[Row], height_tol: float = HEIGHT_TOLERANCE_M) -> Comparison:
    """Seed by seed: success identical, cube height within `height_tol`, same steps. Anything else is a problem."""
    problems: list[str] = []
    if not vendor:
        problems.append("the vendor results are empty: nothing to compare against")
    if not ros:
        problems.append("the ROS run produced no results")
    by_vendor, by_ros = {}, {}
    for side, rows, table in (("vendor", vendor, by_vendor), ("ROS", ros, by_ros)):
        for row in rows:
            if row.seed in table:
                problems.append(f"seed {row.seed} appears twice in the {side} results")
            table[row.seed] = row
    bad: set[int] = set()
    for seed in by_vendor:
        if seed not in by_ros:
            problems.append(f"seed {seed} is missing from the ROS results")
            bad.add(seed)
    for seed in by_ros:
        if seed not in by_vendor:
            problems.append(f"seed {seed} is extra in the ROS results (not in the vendor results)")
    max_gap = 0.0
    for seed, v in by_vendor.items():
        r = by_ros.get(seed)
        if r is None:
            continue
        if v.success != r.success:
            problems.append(f"seed {seed}: success differs (vendor {int(v.success)}, ROS {int(r.success)})")
            bad.add(seed)
        gap = abs(v.cube_z - r.cube_z)
        if math.isnan(gap):
            gap = math.inf
        max_gap = max(max_gap, gap)
        if not gap <= height_tol:
            problems.append(f"seed {seed}: cube height differs by {gap:.3g} m (allowed {height_tol:g})")
            bad.add(seed)
        if v.steps != r.steps:
            problems.append(f"seed {seed}: steps differ (vendor {v.steps}, ROS {r.steps})")
            bad.add(seed)
    return Comparison(problems, len(by_vendor) - len(bad), len(by_vendor), max_gap)


def _read(path, side: str, problems: list[str]) -> list[Row]:
    try:
        return read_results(path)
    except ResultsError as ex:
        problems.append(f"the {side} results file is malformed: {ex}")
        return []


def run_case(policy: str, seeds, out_dir: Path, chunk: int, m: float, fault: str = "none",
             step_timeout: float = 10.0) -> tuple[Comparison, list[Row], list[Row]]:
    """One policy ("MODEL.onnx", "hold" or "random:SEED"): the vendor rollout, then the ROS graph, then the comparison."""
    from teleop_il.cpp_policy_v2_parity import cpp_policy_v2_rollout
    out_dir.mkdir(parents=True, exist_ok=False)
    vendor_dir = out_dir / "vendor"
    cpp_policy_v2_rollout(ws.build_vendor_rollout(), policy, seeds, vendor_dir, chunk, m)
    extra: list[str] = []
    vendor_rows = _read(vendor_dir / "cpp_results.txt", "vendor", extra)
    extra += seed_problems(vendor_rows, seeds, "vendor")

    ros_dir = out_dir / "ros"
    ros_dir.mkdir()
    results = ros_dir / "results.txt"
    args = {"scene": vendor_dir / "scene.mjb", "episodes": vendor_dir / "episodes.txt", "results": results,
            "controller_model": vendor_dir / "controller.mjb", "params": vendor_dir / "params.txt", "policy": policy,
            "fault": fault, "step_timeout": step_timeout}
    command = "ros2 launch rll_ros2 lockstep.launch.py " + " ".join(f"{k}:={v}" for k, v in args.items())
    note = ""
    try:
        done = ws.ros_shell(command, extra_setup=ws.WORKSPACE / "install" / "setup.bash", check=False,
                            timeout=120 + 10 * len(seeds))
        (ros_dir / "launch.log").write_text(f"exit {done.returncode}\n--- stdout\n{done.stdout}\n--- stderr\n{done.stderr}")
    except subprocess.TimeoutExpired as ex:
        (ros_dir / "launch.log").write_text(f"timed out\n--- stdout\n{ex.output}\n--- stderr\n{ex.stderr}")
        note = "the ROS launch timed out and was killed"
    ros_rows = _read(results, "ROS", extra) if results.exists() else []
    comparison = compare_results(vendor_rows, ros_rows)
    comparison.problems.extend(extra + status_problems(results) + ([note] if note else []))
    return comparison, vendor_rows, ros_rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--policy", type=Path, default=ws.POLICY_DEFAULT, help="a state-policy-v2 folder (policy.onnx, run.json)")
    parser.add_argument("--n", type=int, default=100, help="how many of the 100 development seeds (default all)")
    parser.add_argument("--runs-dir", type=Path, default=ws.REPO / "runs")
    parser.add_argument("--fault", choices=list(FAULTS), default="none")
    parser.add_argument("--step-timeout", type=float, default=10.0, help="seconds the bridge waits for one command")
    args = parser.parse_args(argv)
    if not 1 <= args.n <= len(PARITY_SEEDS):
        parser.error(f"--n must be between 1 and {len(PARITY_SEEDS)}")
    seeds = PARITY_SEEDS[:args.n]
    info = json.loads((args.policy / "run.json").read_text())
    if info["execute"] != "ensemble":
        print(f"{args.policy.name} was run with execute={info['execute']}; the rollouts implement 'ensemble' only")
        return 2
    chunk, m = int(info["chunk"]), float(info["m"])

    started = time.time()
    ws.build_workspace()
    folder = new_run_folder(args.runs_dir, "ros2-parity")
    cases = {"policy": (str(args.policy / "policy.onnx"), args.fault), "hold": ("hold", "none"),
             "random": ("random:0", "none")}
    problems: list[str] = []
    summary = {}
    for name, (policy, fault) in cases.items():
        comparison, vendor_rows, ros_rows = run_case(policy, seeds, folder / name, chunk, m, fault, args.step_timeout)
        v, r = sum(x.success for x in vendor_rows), sum(x.success for x in ros_rows)
        summary[name] = {"vendor_lifts": v, "ros_lifts": r, "equal": comparison.equal, "n": comparison.n,
                         "max_height_gap_m": comparison.max_height_gap, "problems": comparison.problems}
        problems += [f"{name}: {p}" for p in comparison.problems]
        print(f"{name}: vendor lifts {v}/{len(seeds)}, ROS lifts {r}/{len(seeds)}, "
              f"equal on {comparison.equal}/{comparison.n} seeds, largest cube height gap {comparison.max_height_gap:.3g} m")
    ros_hold, ros_random = summary["hold"]["ros_lifts"], summary["random"]["ros_lifts"]
    if ros_hold > NULL_HOLD_MAX_SUCCESSES:
        problems.append(f"the ROS do-nothing policy lifted {ros_hold}/{len(seeds)} (allowed {NULL_HOLD_MAX_SUCCESSES})")
    if ros_random > NULL_RANDOM_MAX_SUCCESSES:
        problems.append(f"the ROS random policy lifted {ros_random}/{len(seeds)} (allowed {NULL_RANDOM_MAX_SUCCESSES})")
    print(f"ROS null checks: do-nothing {ros_hold}/{len(seeds)}, random {ros_random}/{len(seeds)}")
    passed = not problems
    (folder / "result.json").write_text(json.dumps({
        "passed": passed, "policy": str(args.policy), "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "fault": args.fault,
        "height_tolerance_m": HEIGHT_TOLERANCE_M, "seconds": time.time() - started, "cases": summary,
        "problems": problems}, indent=2))
    print(f"run folder: {folder}")
    shown = problems[:12]
    print("ROS 2 parity: " + ("PASS" if passed else "FAIL\n  " + "\n  ".join(shown) +
                              (f"\n  ... and {len(problems) - 12} more" if len(problems) > 12 else "")))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
