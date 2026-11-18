"""F1: how well the webcam teleop tracks, scored from a recorded session log against the simulator's own state.

A session log (`--log` of the live demo) holds the hand landmarks, the commanded target, the key presses and `ee`, the
gripper position MuJoCo reported during the session. Controller error, jitter and lag read `ee` as the ground truth. The
replay feeds the landmarks to `Teleop` and `Env` again: its targets must equal the logged ones (checked, exact), and its
gripper position is only a timing cross-check, because the live loop advanced physics to a clock reading that is not in
the log (median 1 mm, p95 8 mm apart on real sessions)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from teleop_il.env import Env
from teleop_il.teleop import HandFrame, Teleop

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

