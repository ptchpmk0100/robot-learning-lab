"""Diagnose sorting failures and measure gripper-frame error from saved commands.

Use "tally HARNESS.json --traces TRACES.json" to write a failure table, and
"check RESULT.json HARNESS.json" to check a saved table against the harness.
The trace file has an "episodes" list with tray, seed, success (from simulator
state), and rows for each episode. Each row has step, ee_cube and bottom (both
in metres), grasp (simultaneous jaw contacts), and in_tray (cube centre in the
requested tray's XY bounds). The trace's result digest must match the harness
result. Use --allow-undigested for a legacy sidecar with no digest. To use
embedded traces, omit --traces and include a "trace" object with success and
rows in each harness episode.

Use "check-close DEMOS PREDICTIONS.npy" for the close-frame check. Predictions
are six joint targets per episode, one row at the expert's first close command.
Rows follow DEMOS/tasks.json order, or the zero-based indices passed to --episodes.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from rll.gate import null_verdict
from rll.run_folder import new_run_folder
from rll.seeds import SORT_DEMO_SEEDS
from rll.sort_harness import result_digest
from rll.sort_scene import TRAYS, sentence_for

STAGES = {
    1: "Never within 3 cm of the cube",
    2: "Reached, never grasped",
    3: "Grasped, never lifted",
    4: "Lifted, never over the tray",
    5: "Over the tray, never sorted",
}
LIFT_BOTTOM_M = 0.03
CLOSE_LIMIT_MM = 5.0
INPUT_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError, EOFError, BadZipFile)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def seed_of(episode):
    seed = episode["seed"]
    require(type(seed) is int and seed >= 0, f"invalid seed {seed!r}")
    return seed


def success_of(episode):
    flag = episode["success"]
    require(type(flag) is bool, f"seed {episode['seed']}: success must be a boolean")
    return flag


def keyed_episodes(episodes):
    require(isinstance(episodes, list) and episodes, "episodes must be a nonempty list")
    indexed = {}
    for episode in episodes:
        seed, tray = seed_of(episode), episode["tray"]
        require(tray in TRAYS, f"seed {seed}: unknown tray {tray!r}")
        key = (tray, seed)
        require(key not in indexed, f"duplicate episode {tray}/{seed}")
        success_of(episode)
        indexed[key] = episode
    return indexed


def harness_episodes(data):
    require(data["task"] == "sort", "expected a sorting harness result")
    seeds, trays = data["seeds"], data["trays"]
    require(isinstance(seeds, list) and seeds and all(type(s) is int and s >= 0 for s in seeds),
            "seeds must be a nonempty list of nonnegative integers")
    require(len(set(seeds)) == len(seeds), "duplicate harness seeds")
    require(isinstance(trays, list) and trays, "trays must be a nonempty list")
    episodes, seen = [], set()
    for row in trays:
        tray, entries, null = row["tray"], row["episodes"], row["null"]
        require(tray in TRAYS and tray not in seen, f"invalid or repeated tray {tray!r}")
        seen.add(tray)
        require(isinstance(entries, list), f"{tray}: episodes must be a list")
        require([seed_of(episode) for episode in entries] == seeds, f"{tray}: episode seeds disagree with the seed list")
        require(type(row["n"]) is int and row["n"] == len(seeds), f"{tray}: episode count disagrees")
        require(type(row["successes"]) is int and row["successes"] == sum(map(success_of, entries)),
                f"{tray}: success count disagrees with episode flags")
        for episode in entries:
            ended = episode["ended"]
            require(ended in (*TRAYS, "none") and (not episode["success"] or ended == tray),
                    f"{tray}/{episode['seed']}: final tray disagrees with the episode")
            episodes.append({**episode, "tray": tray})
        require(type(null["n"]) is int and null["n"] == len(seeds), f"{tray}: null check counts use different seeds")
        hold, random = null["do_nothing"], null["random"]
        require(all(type(n) is int and 0 <= n <= len(seeds) for n in (hold, random)), f"{tray}: invalid null counts")
        problems = null_verdict(len(seeds), hold, random)
        require(not problems, f"{tray}: {', '.join(problems)}")
    return keyed_episodes(episodes)


def classify(success, rows):
    """Return the first unreached V17 stage, or None for a simulator success."""
    require(isinstance(rows, list) and rows, "trace rows must be a nonempty list")
    near, grasped, lifted, over = False, False, False, False
    for step, row in enumerate(rows):
        require(type(row["step"]) is int and row["step"] == step, f"expected step {step}")
        distance, bottom = row["ee_cube"], row["bottom"]
        grasp, in_tray = row["grasp"], row["in_tray"]
        require(all(type(value) in (float, int) and math.isfinite(value) for value in (distance, bottom))
                and distance >= 0, f"step {step}: invalid distance or cube height")
        require(type(grasp) is bool and type(in_tray) is bool, f"step {step}: grasp and in_tray must be booleans")
        near |= distance < 0.03
        grasped |= grasp
        lifted |= bottom >= LIFT_BOTTOM_M
        over |= lifted and in_tray
    return None if success else next((stage for stage, reached in enumerate((near, grasped, lifted, over), 1)
                                     if not reached), 5)


def compare_flags(episodes, harness):
    def labels(keys):
        return ", ".join(f"{tray}/{seed}" for tray, seed in sorted(keys))

    missing, extra = harness.keys() - episodes.keys(), episodes.keys() - harness.keys()
    different = [key for key in harness.keys() & episodes.keys() if episodes[key]["success"] != harness[key]["success"]]
    problems = []
    for label, keys in (("missing seeds", missing), ("unexpected seeds", extra), ("disagreeing success flags", different)):
        if keys:
            problems.append(f"{label} {labels(keys)}")
    require(not problems, ", ".join(problems))


def tally(episodes):
    counts = Counter(episode["stage"] for episode in episodes.values())
    return {str(stage): counts[stage] for stage in STAGES}


def phase_result(harness, traces):
    compare_flags(traces, harness)
    episodes = []
    for (tray, seed), episode in traces.items():
        try:
            stage = classify(episode["success"], episode["rows"])
        except INPUT_ERRORS as error:
            raise ValueError(f"{tray}/{seed}: {error}") from None
        episodes.append({"tray": tray, "seed": seed, "success": episode["success"], "stage": stage})
    indexed = keyed_episodes(episodes)
    return {"episodes": episodes, "tally": tally(indexed),
            "failed": sum(not episode["success"] for episode in episodes)}


def check_result(result, harness):
    episodes = keyed_episodes(result["episodes"])
    compare_flags(episodes, harness)
    for key, episode in episodes.items():
        stage = episode["stage"]
        valid = stage is None if episode["success"] else type(stage) is int and stage in STAGES
        require(valid, f"{key[0]}/{key[1]}: stage disagrees with the success flag")
    expected, stored = tally(episodes), result["tally"]
    failed = sum(not episode["success"] for episode in harness.values())
    require(isinstance(stored, dict) and all(type(value) is int for value in stored.values()) and stored == expected
            and sum(stored.values()) == failed and type(result["failed"]) is int and result["failed"] == failed,
            "failure tally disagrees with the number or stages of failed episodes")


def read_json(path, validate):
    try:
        return validate(json.loads(path.read_text()))
    except INPUT_ERRORS as error:
        raise ValueError(f"{path}: {error}") from None


def action_array(values, label, count=None):
    array = np.asarray(values)
    require(array.ndim == 2 and array.shape[1] == 6 and len(array) > 0
            and (count is None or len(array) == count)
            and array.dtype.kind in "fiu" and np.isfinite(array).all(),
            f"{label} must contain finite joint targets with shape ({count or 'frames'}, 6)")
    return array


def close_frame_errors(demos: Path, predicted_actions: np.ndarray, episodes=None) -> list[dict]:
    """Compare predicted and expert target poses at the expert's first close command."""
    import mujoco
    from teleop_il.env import ARM_JOINTS
    from teleop_il.ik import GRIPPER_CLOSED

    from rll.sort_scene import build_sort_model

    entries = read_json(demos / "tasks.json", lambda data: data["episodes"])
    require(isinstance(entries, list) and entries, "demo episodes must be a nonempty list")
    selected = list(range(len(entries))) if episodes is None else list(episodes)
    require(all(type(i) is int and 0 <= i < len(entries) for i in selected) and len(set(selected)) == len(selected),
            "demo episode indices must be distinct and in range")
    predicted = action_array(predicted_actions, "predictions", len(selected))
    model = build_sort_model()
    data = mujoco.MjData(model)
    joints = [int(model.joint(name).qposadr[0]) for name in ARM_JOINTS]
    bounds = model.actuator_ctrlrange
    tray_for = {sentence_for(tray): tray for tray in TRAYS}

    def position(action):
        data.qpos[joints] = np.clip(action, bounds[:, 0], bounds[:, 1])
        mujoco.mj_kinematics(model, data)
        return data.site("gripperframe").xpos.copy()

    errors = []
    for index, prediction in zip(selected, predicted, strict=True):
        try:
            entry = entries[index]
            seed, tray = seed_of(entry), tray_for[entry["sentence"]]
            require(seed in SORT_DEMO_SEEDS, f"seed {seed} is outside the sorting demo block")
            filename = entry["file"]
            require(isinstance(filename, str) and Path(filename).name == filename and filename.endswith(".npz"),
                    "expected an episode .npz filename")
            with np.load(demos / "dataset" / filename, allow_pickle=False) as archive:
                actions = action_array(archive["joint_targets"], "demo actions")
            closed = np.flatnonzero(np.isclose(actions[:, -1], GRIPPER_CLOSED, rtol=0, atol=1e-6))
            require(closed.size > 0, "demo has no close command")
            step = int(closed[0])
            error_mm = float(1000 * np.linalg.norm(position(prediction) - position(actions[step])))
            errors.append({"episode": index, "seed": seed, "tray": tray, "step": step, "error_mm": error_mm})
        except INPUT_ERRORS as error:
            raise ValueError(f"{demos}: episode {index}: {error}") from None
    return errors


def close_check(args):
    with args.predictions.open("rb") as stream:
        predictions = np.load(stream, allow_pickle=False)
        if isinstance(predictions, np.lib.npyio.NpzFile):
            predictions.close()
            raise TypeError("predictions must be a .npy array")
    errors = close_frame_errors(args.demos, predictions, args.episodes)
    for tray in TRAYS:
        values = [row["error_mm"] for row in errors if row["tray"] == tray]
        if values:
            print(f"{tray}: mean {np.mean(values):.3f} mm, max {max(values):.3f} mm")
    for row in errors:
        print(f"{row['tray']}/{row['seed']} step {row['step']}: {row['error_mm']:.3f} mm")
    misses = [f"{row['tray']}/{row['seed']}" for row in errors if row["error_mm"] > CLOSE_LIMIT_MM]
    require(not misses, f"close-frame error exceeds {CLOSE_LIMIT_MM:g} mm for {', '.join(misses)}")


def sidecar_traces(data, expected_digest, allow_undigested):
    require(isinstance(data, dict), "expected a trace object")
    undigested = "result_sha256" not in data
    if undigested:
        require(allow_undigested, "missing result digest (use --allow-undigested for an older sidecar)")
    else:
        digest = data["result_sha256"]
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "invalid result digest")
        require(digest == expected_digest, "trace result digest does not match the harness result")
    return keyed_episodes(data["episodes"]), undigested


def build_table(args, harness, harness_data):
    undigested = False
    if args.traces is None:
        traces = []
        for (tray, seed), episode in harness.items():
            trace = episode.get("trace")
            require(isinstance(trace, dict), f"{tray}/{seed}: harness has no phase trace, supply --traces")
            traces.append({**trace, "tray": tray, "seed": seed})
        traces = keyed_episodes(traces)
    else:
        expected_digest = result_digest(harness_data)
        traces, undigested = read_json(
            args.traces, lambda data: sidecar_traces(data, expected_digest, args.allow_undigested))
    result = phase_result(harness, traces)
    check_result(result, harness)
    result["harness"] = str(args.harness)
    result["traces"] = None if args.traces is None else str(args.traces)
    lines = ["Stage  Failed  First stage not reached"]
    lines.extend(f"{stage:>5}  {result['tally'][str(stage)]:>6}  {label}" for stage, label in STAGES.items())
    lines.append(f"Total  {result['failed']:>6}  Failed episodes")
    if undigested:
        lines.append("Used an undigested trace sidecar (--allow-undigested).")
    table = "\n".join(lines) + "\n"
    folder = new_run_folder(args.runs_dir, "sort-failure-phase")
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (folder / "output.txt").write_text(table)
    print(table, end="")
    print(f"PASS: {folder}")


class FailParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main(argv=None):
    parser = FailParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("tally", help="classify saved harness traces and write a new run")
    build.add_argument("harness", type=Path)
    build.add_argument("--traces", type=Path)
    build.add_argument("--allow-undigested", action="store_true", help="accept legacy trace sidecars without a digest")
    build.add_argument("--runs-dir", type=Path, default=Path("runs"))
    check = commands.add_parser("check", help="verify a saved phase result against the harness")
    check.add_argument("result", type=Path)
    check.add_argument("harness", type=Path)
    probe = commands.add_parser("check-close", help="check saved predictions at the demo close frame")
    probe.add_argument("demos", type=Path)
    probe.add_argument("predictions", type=Path)
    probe.add_argument("--episodes", type=int, nargs="+")
    try:
        args = parser.parse_args(argv)
        if args.command == "check-close":
            close_check(args)
        else:
            harness_data, harness = read_json(args.harness, lambda data: (data, harness_episodes(data)))
            if args.command == "tally":
                build_table(args, harness, harness_data)
            else:
                read_json(args.result, lambda result: check_result(result, harness))
                print(f"PASS: {args.result}")
    except (*INPUT_ERRORS, RuntimeError) as error:
        print("FAIL: " + " ".join(str(error).splitlines()))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
