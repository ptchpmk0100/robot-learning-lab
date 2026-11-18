"""F1, how well the webcam teleop tracks, scored from a recorded session log against the simulator's own state.

A session log (`--log` of the live demo) holds the hand landmarks, the commanded target, the key presses and `ee`, the
gripper position MuJoCo reported during the session. Controller error, jitter and lag read `ee` as the ground truth. The
replay feeds the landmarks to `Teleop` and `Env` again: its targets must equal the logged ones (checked, exact), and its
gripper position is only a timing cross-check, because the live loop advanced physics to a clock reading that is not in
the log (median 1 mm, p95 8 mm apart on real sessions)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from teleop_il.diagnose import estimate_lag_s
from teleop_il.env import Env
from teleop_il.teleop import HandFrame, Teleop, TeleopConfig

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


def standing_jitter(log: dict[str, np.ndarray], start_key: str = "3", end_key: str = "4") -> dict:
    """How much the real gripper wobbles while the hand is held still (between the `3` and `4` markers), in mm."""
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
    return log["ee"][window].mean(axis=0), log["filtered"][window, :2].mean(axis=0)


def ruler_scale(log: dict[str, np.ndarray], ruler_m: float = RULER_M) -> dict:
    """Arm travel per hand travel along the ruler. Each `1` marker (hand at the start mark) is paired with the `2` marker
    that follows (hand at the far mark); the axis is the one the arm moved most along. The scale of a repeat is the arm's
    travel divided by the ruler distance (1.0 = arm and hand move the same distance). `m_per_image` is the arm's travel
    per image width (left-right) or height (up-down), signed so that the design gain (0.6, 0.5) comes out positive.
    A repeat whose target reached the workspace limit is left out and counted in `clipped`: the arm could not follow."""
    cfg = TeleopConfig()
    marks = sorted([(int(i), "1") for i in marker_frames(log, "1")] + [(int(i), "2") for i in marker_frames(log, "2")])
    if [k for _, k in marks] != ["1", "2"] * (len(marks) // 2):
        raise ValueError("the ruler markers 1 and 2 must alternate 1, 2, 1, 2 ...: got " + "".join(k for _, k in marks))
    out = {name: {"n": 0, "clipped": 0, "scale": [], "m_per_image": []} for name in ("left_right", "up_down")}
    for (start, _), (end, _) in zip(marks[0::2], marks[1::2]):
        (ee_a, img_a), (ee_b, img_b) = _pose_at(log, start), _pose_at(log, end)
        d_arm, d_img = ee_b - ee_a, img_b - img_a
        axis = "left_right" if abs(d_arm[1]) >= abs(d_arm[2]) else "up_down"
        target = log["target"][end]
        if np.any(target <= np.array(cfg.low) + 1e-9) or np.any(target >= np.array(cfg.high) - 1e-9):
            out[axis]["clipped"] += 1
            continue
        arm, image = (d_arm[1], d_img[0]) if axis == "left_right" else (d_arm[2], -d_img[1])
        out[axis]["n"] += 1
        out[axis]["scale"].append(float(abs(arm) / ruler_m))
        out[axis]["m_per_image"].append(float(arm / image) if abs(image) > 1e-9 else float("nan"))
    for entry in out.values():
        s = np.array(entry["scale"])
        entry["spread"] = float((s.max() - s.min()) / s.mean()) if len(s) else float("nan")
    return out

