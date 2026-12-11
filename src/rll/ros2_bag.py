"""Record and exactly replay the ROS 2 lock-step bridge through MCAP.

``python -m rll.ros2_bag record --n N`` records fresh simulator states and joint commands.
``python -m rll.ros2_bag check --n N [--record RUN]`` replays those commands into a fresh simulator.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from rll import ros2_parity as parity
from rll import ros2_workspace as ws
from rll.run_folder import new_run_folder
from rll.seeds import DEV_V2

BAG_SEEDS = DEV_V2
CASES = ("policy", "hold", "random")
NULL_HOLD_MAX_SUCCESSES = 0
NULL_RANDOM_MAX_SUCCESSES = 2


class CheckError(ValueError):
    """An input or artifact that cannot be checked safely."""


def _read_text(path: Path, label: str) -> str:
    try:
        return path.read_text()
    except (OSError, UnicodeError) as ex:
        raise CheckError(f"cannot read {label} {path}: {ex}") from None


def _read_json(path: Path, label: str = "JSON file"):
    try:
        return json.loads(_read_text(path, label))
    except json.JSONDecodeError as ex:
        raise CheckError(f"malformed {label} {path}: {ex.msg} at line {ex.lineno} column {ex.colno}") from None


def _rows(path: Path, label: str) -> list[parity.Row]:
    rows = []
    for number, line in enumerate(_read_text(path, label).splitlines(), start=1):
        fields = line.split()
        if len(fields) != 5:
            raise CheckError(f"malformed {label} {path}: line {number} must contain exactly "
                             f"`seed success cube_z lift steps`: {line!r}")
        seed_text, success_text, cube_z_text, lift_text, steps_text = fields
        if success_text not in ("0", "1"):
            raise CheckError(f"malformed {label} {path}: line {number} success must be exactly 0 or 1")
        integer_pattern = re.compile(r"0|[1-9]\d*")
        numeric_pattern = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
        if not integer_pattern.fullmatch(seed_text) or not integer_pattern.fullmatch(steps_text):
            raise CheckError(f"malformed {label} {path}: line {number} seed and steps must be integers")
        if not numeric_pattern.fullmatch(cube_z_text) or not numeric_pattern.fullmatch(lift_text):
            raise CheckError(f"malformed {label} {path}: line {number} cube_z and lift must be numbers")
        try:
            seed, cube_z, lift, steps = int(seed_text), float(cube_z_text), float(lift_text), int(steps_text)
        except ValueError:
            raise CheckError(f"malformed {label} {path}: line {number} has an invalid numeric field") from None
        if steps == 0:
            raise CheckError(f"malformed {label} {path}: line {number} steps must be positive")
        if not math.isfinite(cube_z) or not math.isfinite(lift):
            raise CheckError(f"malformed {label} {path}: line {number} has a non-finite value")
        rows.append(parity.Row(seed, success_text == "1", cube_z, lift, steps))
    if not rows:
        raise CheckError(f"malformed {label} {path}: file is empty")
    return rows


def _exact_rows(wanted: list[parity.Row], got: list[parity.Row], label: str, seeds) -> None:
    problems = parity.seed_problems(wanted, seeds, f"recorded {label}")
    problems += parity.seed_problems(got, seeds, f"replayed {label}")
    if problems:
        raise CheckError(problems[0])
    fields = ("seed", "success", "cube_z", "lift", "steps")
    for index, (left, right) in enumerate(zip(wanted, got, strict=True)):
        for field in fields:
            if getattr(left, field) != getattr(right, field):
                raise CheckError(f"{label} first differing result {index}, field {field}: recorded "
                                 f"{getattr(left, field)!r}, replayed {getattr(right, field)!r}")


def _simulator_status(path: Path, label: str) -> str:
    text = _read_text(path, label).strip()
    if text != "ok":
        raise CheckError(f"{label} is not successful: {text or 'empty'}")
    return text


def _replay_status(path: Path, label: str) -> tuple[str, int, int]:
    text = _read_text(path, label).strip()
    match = re.fullmatch(r"ok: ([1-9]\d*) commands, ([1-9]\d*) states equal", text)
    if match is None:
        raise CheckError(f"{label} is malformed or not successful: {text or 'empty'}")
    commands, states = map(int, match.groups())
    if states != commands + 1:
        raise CheckError(f"{label} has {commands} commands and {states} states; expected one terminal state")
    return text, commands, states


def _state_comparison(path: Path, label: str, commands: int, states: int, expected_steps: list[int]) -> None:
    rows = []
    for number, line in enumerate(_read_text(path, label).splitlines(), start=1):
        fields = line.split()
        if len(fields) != 4:
            raise CheckError(f"malformed {label}: line {number} must contain exactly "
                             f"`episode step reset done`: {line!r}")
        if not all(re.fullmatch(r"0|[1-9]\d*", field) for field in fields):
            raise CheckError(f"malformed {label}: line {number} fields must be non-negative integers")
        try:
            row = tuple(int(field) for field in fields)
        except ValueError:
            raise CheckError(f"malformed {label}: line {number} fields must be integers") from None
        _, _, reset, done = row
        if reset not in (0, 1) or done not in (0, 1):
            raise CheckError(f"malformed {label}: line {number} has an invalid field value")
        rows.append(row)
    expected_commands = sum(expected_steps)
    if commands != expected_commands:
        raise CheckError(f"malformed {label}: status reports {commands} commands; results report {expected_commands} steps")
    if len(rows) != states or len(rows) - 1 != commands:
        raise CheckError(f"malformed {label}: transcript has {len(rows)} states; status reports {states}")
    expected = [(episode, step, int(step == 0), 0)
                for episode, step_count in enumerate(expected_steps) for step in range(step_count)]
    expected.append((len(expected_steps), 0, 0, 1))
    for index, (got, wanted) in enumerate(zip(rows, expected, strict=True)):
        if got != wanted:
            raise CheckError(f"malformed {label}: state {index} is {got}, expected {wanted}")


def _quoted_args(values: dict[str, object]) -> str:
    return " ".join(f"{key}:={shlex.quote(str(value))}" for key, value in values.items())


def _ros(command: str, log: Path, timeout: float) -> None:
    try:
        done = ws.ros_shell(command, extra_setup=ws.WORKSPACE / "install" / "setup.bash", check=False, timeout=timeout)
        log.write_text(f"exit {done.returncode}\n--- stdout\n{done.stdout}\n--- stderr\n{done.stderr}")
    except subprocess.TimeoutExpired as ex:
        log.write_text(f"timed out\n--- stdout\n{ex.output or ''}\n--- stderr\n{ex.stderr or ''}")
        raise CheckError(f"ROS launch timed out after {timeout:g} s (see {log})") from None
    if done.returncode != 0:
        raise CheckError(f"ROS launch exited {done.returncode} (see {log})")


def _build_workspace() -> Path:
    """Build this ROS workspace with the task's deliberately small worker count."""
    import mujoco
    from teleop_il.cpp_parity import ORT_DIR

    cmake_args = (f"-DMUJOCO_DIR={Path(mujoco.__file__).parent} -DONNXRUNTIME_DIR={ORT_DIR} "
                  "-DCMAKE_BUILD_TYPE=Release")
    done = ws.ros_shell(f"colcon build --parallel-workers 1 --cmake-args {cmake_args}", cwd=ws.WORKSPACE,
                        check=False)
    if done.returncode != 0:
        raise CheckError(f"colcon build failed (exit {done.returncode}):\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    return ws.WORKSPACE / "install"


def _bag_topic_counts(bag: Path, label: str) -> tuple[int, int]:
    done = ws.ros_shell(f"ros2 bag info {shlex.quote(str(bag))}", check=False)
    if done.returncode != 0:
        raise CheckError(f"cannot inspect {label} {bag}: {(done.stderr or done.stdout).strip()}")
    found = {}
    for topic, message_type, count in re.findall(
            r"Topic: (\S+) \| Type: (\S+) \| Count: (\d+) \|", done.stdout):
        found[topic] = (message_type, int(count))
    expected = {"/sim_state": "rll_interfaces/msg/SimState",
                "/joint_command": "rll_interfaces/msg/JointCommand"}
    if {topic: found.get(topic, (None, 0))[0] for topic in expected} != expected:
        raise CheckError(f"{label} topics/types differ: {found}")
    states, commands = found["/sim_state"][1], found["/joint_command"][1]
    if states != commands + 1:
        raise CheckError(f"{label} has {states} states and {commands} commands; expected one terminal state")
    return states, commands


def _policy_settings(policy: Path) -> tuple[int, float]:
    info = _read_json(policy / "run.json", "policy run.json")
    try:
        if info["execute"] != "ensemble":
            raise CheckError(f"policy execute mode is {info['execute']!r}, expected 'ensemble'")
        chunk, blend = int(info["chunk"]), float(info["m"])
    except (KeyError, TypeError, ValueError) as ex:
        raise CheckError(f"malformed policy run.json: {ex}") from None
    if not (policy / "policy.onnx").is_file():
        raise CheckError(f"policy model is missing: {policy / 'policy.onnx'}")
    return chunk, blend


def _case_policy(name: str, policy: Path) -> str:
    return {"policy": str(policy / "policy.onnx"), "hold": "hold", "random": "random:0"}[name]


def _record_case(folder: Path, name: str, policy: Path, seeds, chunk: int, blend: float, step_timeout: float) -> dict:
    from teleop_il.cpp_policy_v2_parity import cpp_policy_v2_rollout

    case = folder / name
    case.mkdir()
    vendor = case / "vendor"
    cpp_policy_v2_rollout(ws.build_vendor_rollout(), _case_policy(name, policy), seeds, vendor, chunk, blend)
    original = case / "original"
    original.mkdir()
    results = original / "results.txt"
    bag = case / "bag"
    command = "ros2 launch rll_ros2 bag_record.launch.py " + _quoted_args({
        "scene": vendor / "scene.mjb", "episodes": vendor / "episodes.txt", "results": results,
        "controller_model": vendor / "controller.mjb", "params": vendor / "params.txt",
        "policy": _case_policy(name, policy), "bag": bag, "step_timeout": step_timeout})
    _ros(command, original / "launch.log", 180 + 10 * len(seeds))
    _simulator_status(Path(str(results) + ".status"), f"{name} simulator status")
    vendor_rows = _rows(vendor / "cpp_results.txt", f"{name} independent vendor results")
    original_rows = _rows(results, f"{name} recorded simulator results")
    _exact_rows(vendor_rows, original_rows, name, seeds)
    if not (bag / "metadata.yaml").is_file() or not list(bag.glob("*.mcap")):
        raise CheckError(f"{name} recorder did not produce an MCAP bag in {bag}")
    _bag_topic_counts(bag, f"{name} bag")
    return {"name": name, "bag": str(Path(name) / "bag"), "vendor": str(Path(name) / "vendor"),
            "results": str(Path(name) / "original" / "results.txt"), "lifts": sum(x.success for x in original_rows)}


def _validate_nulls(lifts: dict[str, int], n: int) -> None:
    if lifts["hold"] > NULL_HOLD_MAX_SUCCESSES:
        raise CheckError(f"do-nothing null lifted {lifts['hold']}/{n} (allowed 0)")
    if lifts["random"] > NULL_RANDOM_MAX_SUCCESSES:
        raise CheckError(f"random null lifted {lifts['random']}/{n} (allowed at most 2)")


def _record(args, folder: Path) -> dict:
    chunk, blend = _policy_settings(args.policy)
    seeds = BAG_SEEDS[:args.n]
    _build_workspace()
    cases = []
    for name in CASES:
        cases.append(_record_case(folder, name, args.policy, seeds, chunk, blend, args.step_timeout))
        print(f"recorded {name}: {cases[-1]['lifts']}/{len(seeds)} lifts")
    lifts = {case["name"]: case["lifts"] for case in cases}
    _validate_nulls(lifts, len(seeds))
    manifest = {"format": 1, "kind": "ros2-bag-record", "n": len(seeds), "seeds": list(seeds),
                "policy": str(args.policy.resolve()), "cases": cases}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return {"n": len(seeds), "lifts": lifts, "manifest": manifest}


def _latest_record(runs_dir: Path) -> Path:
    candidates = sorted(p.parent for p in runs_dir.glob("*-ros2-bag-record/manifest.json"))
    if not candidates:
        raise CheckError(f"no ros2-bag-record run found under {runs_dir}")
    return candidates[-1]


def _inside(record: Path, relative, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise CheckError(f"manifest {label} must be a non-empty relative path")
    path = (record / relative).resolve()
    try:
        path.relative_to(record.resolve())
    except ValueError:
        raise CheckError(f"manifest {label} escapes the record folder: {relative!r}") from None
    return path


def _manifest(record: Path, n: int) -> tuple[dict, list[int]]:
    data = _read_json(record / "manifest.json", "record manifest")
    try:
        if data["format"] != 1 or data["kind"] != "ros2-bag-record":
            raise CheckError("record manifest has an unsupported format or kind")
        if data["n"] != n or data["seeds"] != list(BAG_SEEDS[:n]):
            raise CheckError(f"record manifest is not exactly --n {n} DEV_V2 seeds")
        names = [case["name"] for case in data["cases"]]
        if names != list(CASES):
            raise CheckError(f"record manifest cases are {names!r}, expected {list(CASES)!r}")
    except (KeyError, TypeError) as ex:
        raise CheckError(f"malformed record manifest: {ex}") from None
    return data, data["seeds"]


def _check_case(record: Path, output: Path, case: dict, seeds, step_timeout: float) -> dict:
    name = case["name"]
    bag = _inside(record, case.get("bag"), f"{name}.bag")
    vendor = _inside(record, case.get("vendor"), f"{name}.vendor")
    original_results = _inside(record, case.get("results"), f"{name}.results")
    original = _rows(original_results, f"{name} recorded simulator results")
    independent = _rows(vendor / "cpp_results.txt", f"{name} independent vendor results")
    _exact_rows(independent, original, f"{name} recording", seeds)
    replay = output / name
    replay.mkdir()
    results = replay / "results.txt"
    replay_status = replay / "replay.status"
    comparison = replay / "states_equal.txt"
    command = "ros2 launch rll_ros2 bag_replay.launch.py " + _quoted_args({
        "scene": vendor / "scene.mjb", "episodes": vendor / "episodes.txt", "results": results, "bag": bag,
        "status": replay_status, "comparison": comparison, "step_timeout": step_timeout})
    _ros(command, replay / "launch.log", 180 + 10 * len(seeds))
    state_summary, command_count, state_count = _replay_status(replay_status, f"{name} replay status")
    _simulator_status(Path(str(results) + ".status"), f"{name} fresh simulator status")
    replayed = _rows(results, f"{name} replayed simulator results")
    _exact_rows(original, replayed, name, seeds)
    _state_comparison(comparison, f"{name} state comparison", command_count, state_count,
                      [row.steps for row in replayed])
    return {"name": name, "lifts": sum(x.success for x in replayed), "equal": len(replayed),
            "state_summary": state_summary}


def _check(args, folder: Path) -> dict:
    record = (args.record or _latest_record(args.runs_dir)).resolve()
    data, seeds = _manifest(record, args.n)
    for case in data["cases"]:
        name = case["name"]
        vendor = _inside(record, case.get("vendor"), f"{name}.vendor")
        original_results = _inside(record, case.get("results"), f"{name}.results")
        original = _rows(original_results, f"{name} recorded simulator results")
        independent = _rows(vendor / "cpp_results.txt", f"{name} independent vendor results")
        _exact_rows(independent, original, f"{name} recording", seeds)
    _build_workspace()
    cases = [_check_case(record, folder, case, seeds, args.step_timeout) for case in data["cases"]]
    lifts = {case["name"]: case["lifts"] for case in cases}
    _validate_nulls(lifts, len(seeds))
    for case in cases:
        print(f"{case['name']}: states and outcome equal on {case['equal']}/{len(seeds)} seeds; {case['state_summary']}")
    print(f"ROS null checks: do-nothing {lifts['hold']}/{len(seeds)}, random {lifts['random']}/{len(seeds)}")
    return {"record": str(record), "n": len(seeds), "lifts": lifts, "cases": cases}


def _run_stage(command: str, args) -> int:
    folder = new_run_folder(args.runs_dir, f"ros2-bag-{command}")
    started = time.time()
    try:
        details = _record(args, folder) if command == "record" else _check(args, folder)
        result = {"passed": True, "seconds": time.time() - started, **details}
        code = 0
    except (CheckError, RuntimeError, OSError) as ex:
        result = {"passed": False, "seconds": time.time() - started, "problems": [str(ex)]}
        code = 1
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    print(f"run folder: {folder}")
    if code:
        print(f"ROS 2 bag {command}: FAIL\n  {result['problems'][0]}")
    else:
        print(f"ROS 2 bag {command}: PASS")
    return code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("record", "check"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--n", type=int, default=100)
        cmd.add_argument("--runs-dir", type=Path, default=ws.REPO / "runs")
        cmd.add_argument("--step-timeout", type=float, default=10.0)
        if name == "record":
            cmd.add_argument("--policy", type=Path, default=ws.POLICY_DEFAULT)
        else:
            cmd.add_argument("--record", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.n <= len(BAG_SEEDS):
        parser.error(f"--n must be between 1 and {len(BAG_SEEDS)}")
    os.environ["ROS_DOMAIN_ID"] = "71"
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    os.environ["OMP_NUM_THREADS"] = "3"
    os.environ["MAKEFLAGS"] = "-j2"
    os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] = "2"
    return _run_stage(args.command, args)


if __name__ == "__main__":
    sys.exit(main())
