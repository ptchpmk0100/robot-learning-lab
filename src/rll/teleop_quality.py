"""`python -m rll.teleop_quality LOG`: F1, how well the webcam teleop tracks, scored from a recorded session log against the simulator's own state.

A session log (`--log` of the live demo) holds the hand landmarks, the commanded target, the key presses and `ee`, the
gripper position MuJoCo reported during the session. Controller error, jitter and lag read `ee` as the ground truth. The
replay feeds the landmarks to `Teleop` and `Env` again: its targets must equal the logged ones (checked, exact), and its
gripper position is only a timing cross-check, because the live loop advanced physics to a clock reading that is not in
the log (median 1 mm, p95 8 mm apart on real sessions)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from teleop_il.diagnose import estimate_lag_s
from teleop_il.env import Env
from teleop_il.teleop import HandFrame, Teleop, TeleopConfig

from rll.run_folder import new_run_folder

_NAN3 = np.full(3, np.nan)
_REPLAY_SEED = 0            # only the arm matters in free air; the cube is placed from the log, so the seed is not read


def load_log(path) -> dict[str, np.ndarray]:
    with np.load(Path(path)) as f:
        return {k: f[k] for k in f.files}


@dataclass(frozen=True)
class Replay:
    t: np.ndarray
    targets: np.ndarray         # (n, 3) commanded gripper target; NaN where the hand was not seen
    ee: np.ndarray              # (n, 3) gripper position read from the simulator after replaying the commands


def replay_session(log: dict[str, np.ndarray], env: Env | None = None) -> Replay:
    """Feed the logged landmarks to a fresh `Teleop` and step a fresh `Env` as the live loop did (a command holds for a
    whole 20 Hz step; physics in 5 ms slices following the logged frame times)."""
    env = env or Env()
    teleop = Teleop()
    t = log["t"]
    dt = env.model.opt.timestep
    targets, ees = np.full((len(t), 3), np.nan), np.full((len(t), 3), np.nan)
    attempt, sim_t, held = log["attempt"][0], 0.0, None
    env.reset(_REPLAY_SEED)
    for i in range(len(t)):
        if log["attempt"][i] != attempt:                         # the live loop reset both at a new attempt
            attempt, sim_t, held = log["attempt"][i], float(t[i - 1]), None    # the loop restarted during the frame before
            env.reset(_REPLAY_SEED)
            env.place_cube(log["cube"][i])
            teleop.reset()
        seen = bool(log["detected"][i])
        out = teleop.update(HandFrame(
            t=float(t[i]), image_landmarks=log["image"][i] if seen else None,
            world_landmarks=log["world"][i] if seen else None, engage=bool(log["engaged"][i]),
            close_gripper=bool(log["key_closed"][i]), forward_m=float(log["forward_m"][i])))
        targets[i] = out.info.get("target", _NAN3)
        while sim_t + dt <= t[i]:
            if env.at_control_boundary or held is None:
                held = out
            env.substep(held.joint_targets)
            sim_t += dt
        ees[i] = env.ee_position()
    return Replay(t=t, targets=targets, ee=ees)


def scored_frames(log: dict[str, np.ndarray]) -> np.ndarray:
    """Frames where the hand drives the arm: clutch engaged, hand seen, and the grasp assist not in control."""
    return log["engaged"].astype(bool) & log["detected"].astype(bool) & (log["assist"] != "active")


def controller_error(log: dict[str, np.ndarray]) -> dict:
    """Commanded target against the gripper position MuJoCo reported during the session (the log's `ee`), in mm."""
    use = scored_frames(log)
    miss = np.abs(log["ee"][use] - log["target"][use]) * 1e3
    norm = np.linalg.norm(log["ee"][use] - log["target"][use], axis=1) * 1e3
    return {"frames": int(use.sum()), "median_abs_mm": [float(v) for v in np.median(miss, axis=0)],
            "median_mm": float(np.median(norm)), "p95_mm": float(np.percentile(norm, 95))}


def marker_frames(log: dict[str, np.ndarray], key: str) -> np.ndarray:
    """Indices of the frames in which the demo window received `key` (any key is logged by name, used or not)."""
    return np.flatnonzero(log["key"] == key)


def _segment(log: dict[str, np.ndarray], start_key: str, end_key: str, first_after: int = 0) -> tuple[int, int]:
    starts = marker_frames(log, start_key)
    starts = starts[starts >= first_after]
    if not len(starts):
        raise ValueError(f"no marker key {start_key!r} (after frame {first_after}) in the log")
    ends = marker_frames(log, end_key)
    ends = ends[ends > starts[0]]
    if not len(ends):
        raise ValueError(f"no marker key {end_key!r} after the {start_key!r} marker in the log")
    return int(starts[0]), int(ends[0])


def standing_jitter(log: dict[str, np.ndarray], start_key: str = "5", end_key: str = "6") -> dict:
    """How much the real gripper wobbles while the hand is held still (between the `5` and `6` markers), in mm."""
    a, b = _segment(log, start_key, end_key)
    use = scored_frames(log)[a:b]
    ee = log["ee"][a:b][use]
    if len(ee) < 10:
        raise ValueError(f"only {len(ee)} scored frames between the still-hand markers: not enough to measure")
    return {"frames": int(len(ee)), "rms_mm": float(np.sqrt(((ee - ee.mean(axis=0)) ** 2).sum(axis=1).mean()) * 1e3)}


def hand_arm_lag_ms(log: dict[str, np.ndarray]) -> dict:
    """How long the real gripper trails the hand (cross-correlation, as `teleop_il.diagnose`), NaN without enough motion.
    The arm's y follows the hand's image u, and the arm's z follows minus the image v."""
    use = scored_frames(log)
    out = {}
    for name, hand, arm in (("left_right", log["raw"][use, 0], log["ee"][use, 1]),
                            ("up_down", -log["raw"][use, 1], log["ee"][use, 2])):
        out[name] = 1000.0 * estimate_lag_s(log["t"][use], hand, arm) if use.sum() > 30 else float("nan")
    return out


RULER_M = 0.10              # the hand moves this far along the ruler between the `1` and `2` markers (the protocol)
_SETTLE_FRAMES = 5          # the hand is held still before each marker; the position is the mean of the last frames


def _pose_at(log: dict[str, np.ndarray], frame: int) -> tuple[np.ndarray, np.ndarray]:
    window = slice(max(frame - _SETTLE_FRAMES + 1, 0), frame + 1)
    image = log["filtered"][window, :2]
    image = image[~np.isnan(image).any(axis=1)]                          # frames in which the hand was not seen have no image position
    return log["ee"][window].mean(axis=0), image.mean(axis=0) if len(image) else np.full(2, np.nan)


AXIS_KEYS = {"left_right": ("1", "2"), "up_down": ("3", "4")}    # start mark, far mark: one pair per block
STILL_KEYS = ("5", "6")                                          # start and end of the still stretch
_WRONG_AXIS_MIN_M = 0.02          # a pair whose arm moved more than this along the other axis was pressed in the wrong block


def ruler_scale(log: dict[str, np.ndarray], ruler_m: float = RULER_M) -> dict:
    """Arm travel per hand travel along the ruler. Left-right repeats are marked `1` (hand at the start mark) and `2` (far
    mark), up-down repeats `3` and `4`. Each pair must alternate; a dropped marker is an error, and so is a pair whose arm
    moved along the other axis (the keys of a block were pressed in the other block). The scale of a repeat is the arm's
    travel divided by the ruler distance (1.0 = arm and hand move the same distance). `m_per_image` is the arm's travel
    per image width (left-right) or height (up-down), signed so that the design gain (0.6, 0.5) comes out positive.
    A repeat whose target reached the workspace limit at any frame between its markers is left out and counted in
    `clipped`: the arm could not follow."""
    cfg = TeleopConfig()
    out = {}
    for axis, (k1, k2) in AXIS_KEYS.items():
        marks = sorted([(int(i), k1) for i in marker_frames(log, k1)] + [(int(i), k2) for i in marker_frames(log, k2)])
        if [k for _, k in marks] != [k1, k2] * (len(marks) // 2):
            raise ValueError(f"the {axis} markers {k1} and {k2} must alternate {k1}, {k2}, {k1}, {k2} ...: got "
                             + "".join(k for _, k in marks))
        entry = out[axis] = {"n": 0, "clipped": 0, "scale": [], "m_per_image": []}
        for (start, _), (end, _) in zip(marks[0::2], marks[1::2]):
            (ee_a, img_a), (ee_b, img_b) = _pose_at(log, start), _pose_at(log, end)
            d_arm, d_img = ee_b - ee_a, img_b - img_a
            arm, other = (d_arm[1], d_arm[2]) if axis == "left_right" else (d_arm[2], d_arm[1])
            if abs(other) > abs(arm) and abs(other) > _WRONG_AXIS_MIN_M:
                raise ValueError(f"{axis} markers {k1}/{k2} at t={log['t'][start]:.1f} s: the arm moved {1e3 * abs(other):.0f} mm "
                                 f"along the other axis and {1e3 * abs(arm):.0f} mm along this one: keys pressed in the wrong block")
            move = log["target"][start:end + 1]                  # the controller shifts its reference at a limit, so the
            if np.any(move <= np.array(cfg.low) + 1e-9) or np.any(move >= np.array(cfg.high) - 1e-9):    # end frame can look free
                entry["clipped"] += 1
                continue
            image = d_img[0] if axis == "left_right" else -d_img[1]
            entry["n"] += 1
            entry["scale"].append(float(abs(arm) / ruler_m))
            entry["m_per_image"].append(float(arm / image) if abs(image) > 1e-9 else float("nan"))
        s_ = np.array(entry["scale"])
        entry["spread"] = float((s_.max() - s_.min()) / s_.mean()) if len(s_) else float("nan")
    return out


# Gates, fixed with Khoi before any number was seen (grill Q4, 2026-11-18). A failed gate is reported, never retuned.
SCALE_BAND = (0.7, 1.4)          # arm cm per hand cm, mean of the repeats, each axis (1:1 is the intent)
SCALE_SPREAD_MAX = 0.30          # (max - min) / mean over the repeats of an axis
REPEATS_MIN = 5                  # usable repeats per axis
CONTROLLER_MEDIAN_MM_MAX = 3.0   # median |target - real gripper|; p95 is reported only
LAG_MS_MAX = 100.0
JITTER_MM_MAX = 1.0
REPLAY_TARGET_MAX_M = 1e-6       # the replay must reproduce the logged targets


def ruler_problems(ruler: dict) -> list[str]:
    problems = []
    for axis, r in ruler.items():
        if r["n"] < REPEATS_MIN:
            problems.append(f"{axis}: {r['n']} usable repeats (clipped {r['clipped']}), need {REPEATS_MIN}")
            continue
        mean = float(np.mean(r["scale"]))
        if not SCALE_BAND[0] <= mean <= SCALE_BAND[1]:
            problems.append(f"{axis}: scale {mean:.2f} outside {SCALE_BAND[0]}-{SCALE_BAND[1]} arm cm per hand cm")
        if r["spread"] > SCALE_SPREAD_MAX:
            problems.append(f"{axis}: repeats spread {r['spread']:.2f} of the mean, more than {SCALE_SPREAD_MAX}")
        seen = [m for m in r["m_per_image"] if np.isfinite(m)]
        if not seen:
            problems.append(f"{axis}: the hand was not seen at any marker, so the gain per image cannot be read")
        elif not float(np.mean(seen)) > 0:
            problems.append(f"{axis}: the arm moves against the hand (metres per image {np.mean(seen):.2f})")
    return problems


def shuffled_markers(log: dict[str, np.ndarray], seed: int = 0) -> dict[str, np.ndarray]:
    """The same log with its ruler markers (1-4) pressed at random frames instead, each pair keeping its count: the ruler
    gate must not pass on it."""
    keys = log["key"].copy()
    counts = {pair: int(np.isin(keys, pair).sum()) for pair in AXIS_KEYS.values()}
    keys[np.isin(keys, [k for pair in AXIS_KEYS.values() for k in pair])] = ""
    rng = np.random.default_rng(seed)
    chosen = rng.choice(np.flatnonzero(keys == ""), size=sum(counts.values()), replace=False)
    offset = 0
    for (k1, k2), n in counts.items():
        spots = np.sort(chosen[offset:offset + n])
        keys[spots] = [k1, k2] * (n // 2) + [k1] * (n % 2)
        offset += n
    return {**log, "key": keys}


def _json_safe(x):
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return float(x) if isinstance(x, (np.floating,)) else int(x) if isinstance(x, np.integer) else x


def _table(result: dict) -> str:
    c, j, lag = result["controller_error"], result.get("jitter"), result["lag_ms"]
    lines = [f"controller error ({c['frames']} frames): median {c['median_mm']:.2f} mm (x y z "
             f"{' '.join(f'{v:.2f}' for v in c['median_abs_mm'])}), p95 {c['p95_mm']:.2f} mm   gate: median <= {CONTROLLER_MEDIAN_MM_MAX:g}",
             f"lag: left-right {lag['left_right']:.0f} ms, up-down {lag['up_down']:.0f} ms   gate: <= {LAG_MS_MAX:g}",
             "standing jitter: " + (f"{j['rms_mm']:.2f} mm rms over {j['frames']} frames   gate: <= {JITTER_MM_MAX:g}" if j else "not measured")]
    for axis, r in (result.get("ruler") or {}).items():
        if r["n"]:
            lines.append(f"ruler {axis}: {r['n']} repeats (clipped {r['clipped']}), scale "
                         f"{' '.join(f'{v:.2f}' for v in r['scale'])}, mean {np.mean(r['scale']):.2f}, spread {r['spread']:.2f}, "
                         f"m per image {np.nanmean(r['m_per_image']) if np.isfinite(r['m_per_image']).any() else float('nan'):.2f}   gate: {SCALE_BAND[0]}-{SCALE_BAND[1]}, spread <= {SCALE_SPREAD_MAX}")
        else:
            lines.append(f"ruler {axis}: no usable repeats (clipped {r['clipped']})")
    rp = result["replay"]
    lines.append(f"replay: targets differ from the log by at most {rp['target_max_mm']:.6f} mm; replayed gripper vs logged: "
                 f"median {rp['ee_median_mm']:.2f}, p95 {rp['ee_p95_mm']:.2f}, max {rp['ee_max_mm']:.2f} mm (timing cross-check, not gated)")
    lines += ["PROBLEMS:"] + [f"  {p}" for p in result["problems"]] if result["problems"] else ["no problems"]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rll.teleop_quality", description=__doc__)
    parser.add_argument("log", type=Path, help="a session log (.npz) written by the live demo with --log")
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    args = parser.parse_args(argv)
    log = load_log(args.log)
    problems: list[str] = []

    replay = replay_session(log)
    use = scored_frames(log)
    target_gap = float(np.abs(replay.targets[use] - log["target"][use]).max()) if use.any() else float("nan")
    ee_gap = np.linalg.norm(replay.ee[use] - log["ee"][use], axis=1) * 1e3 if use.any() else np.array([float("nan")])
    if not target_gap <= REPLAY_TARGET_MAX_M:
        problems.append(f"replay does not reproduce the logged targets (max gap {target_gap * 1e3:.4f} mm)")

    controller = controller_error(log) if use.any() else {"frames": 0, "median_abs_mm": [float("nan")] * 3,
                                                          "median_mm": float("nan"), "p95_mm": float("nan")}
    if not controller["median_mm"] <= CONTROLLER_MEDIAN_MM_MAX:
        problems.append(f"controller error median {controller['median_mm']:.2f} mm above {CONTROLLER_MEDIAN_MM_MAX:g}")
    lag = hand_arm_lag_ms(log)
    for axis, value in lag.items():
        if not value <= LAG_MS_MAX:
            problems.append(f"lag {axis} {value:.0f} ms (above {LAG_MS_MAX:g} or not measurable)")
    jitter = None
    try:
        jitter = standing_jitter(log)
        if jitter["rms_mm"] > JITTER_MM_MAX:
            problems.append(f"standing jitter {jitter['rms_mm']:.2f} mm above {JITTER_MM_MAX:g}")
    except ValueError as e:
        problems.append(f"jitter: marker problem: {e}")
    ruler = None
    try:
        ruler = ruler_scale(log)
        problems += ruler_problems(ruler)
    except ValueError as e:
        problems.append(f"ruler: marker problem: {e}")

    null_checks = {}
    if ruler is not None:
        try:
            null_checks["shuffled_markers_fail_the_scale_gate"] = bool(ruler_problems(ruler_scale(shuffled_markers(log))))
        except ValueError:
            null_checks["shuffled_markers_fail_the_scale_gate"] = True
        if not all(null_checks.values()):
            problems.append("null check failed: the scale gate passes with the markers at random frames")

    result = _json_safe({
        "command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.teleop_quality",
                    *(argv if argv is not None else sys.argv[1:])],
        "log": str(args.log), "log_sha256": hashlib.sha256(args.log.read_bytes()).hexdigest(), "frames": len(log["t"]),
        "gates": {"scale_band": SCALE_BAND, "scale_spread_max": SCALE_SPREAD_MAX, "repeats_min": REPEATS_MIN,
                  "controller_median_mm_max": CONTROLLER_MEDIAN_MM_MAX, "lag_ms_max": LAG_MS_MAX, "jitter_mm_max": JITTER_MM_MAX},
        "replay": {"target_max_mm": target_gap * 1e3, "ee_median_mm": float(np.median(ee_gap)),
                   "ee_p95_mm": float(np.percentile(ee_gap, 95)), "ee_max_mm": float(np.max(ee_gap))},
        "controller_error": controller, "lag_ms": lag, "jitter": jitter, "ruler": ruler,
        "null_checks": null_checks, "problems": problems, "passed": not problems})
    table = _table(result)
    folder = new_run_folder(Path(args.runs_dir), "teleop-quality")
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(table)
    print(f"{'PASS' if not problems else 'FAIL'}: {folder}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
