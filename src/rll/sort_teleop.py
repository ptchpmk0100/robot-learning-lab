"""Record webcam sorting demonstrations at the scripted demo control rate.

The cue is empty until a configurable control step (by default the first
completed step) and stays visible through the end of the attempt. The cube
layout and tray use SortEnv's seed mapping. A named-tray session selects
seeds that already map to that tray.

The assist treats a close request as permission to close once the measured
gripper enters the sorting grasp zone. It then holds that close until the
operator opens the gripper. The zone uses the foundation's horizontal radius
and height limit around the sorting grasp point, and the arm stays under
manual control throughout.

``--episodes`` counts attempts and defaults to the pilot size. Completed live
sessions reserve their attempted seeds within the output directory. Synthetic
runs use the same seed mapping and carry a separate source label.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
from teleop_il.assist import AssistConfig
from teleop_il.dataset import MANIFEST, DatasetWriter, Episode
from teleop_il.display import Display
from teleop_il.env import CONTROL_DT, CONTROL_HZ
from teleop_il.ik import GRIPPER_CLOSED, GRIPPER_OPEN
from teleop_il.teleop import HandFrame, Teleop, TeleopConfig, TeleopOutput

from rll.run_folder import new_run_folder
from rll.seeds import HUMAN_SORT_MORE_SEEDS
from rll.seeds import HUMAN_SORT_SEEDS as _FIRST_HUMAN_SEEDS
from rll.sort_expert import SortArmController, SortExpert, grasp_point
from rll.sort_scene import TRAYS, SortEnv

HUMAN_SORT_SEEDS = _FIRST_HUMAN_SEEDS + HUMAN_SORT_MORE_SEEDS   # the first block is used first

SORT_TELEOP_CONFIG = TeleopConfig(low=(0.03, -0.17, 0.015), high=(0.32, 0.21, 0.25))


class ScheduledSortEnv(SortEnv):
    """Sorting scene with a timed reveal of the seed's instruction."""

    def __init__(self, *, sentence_step: int = 1) -> None:
        if sentence_step < 0:
            raise ValueError("sentence_step must be nonnegative")
        self._sentence_time = sentence_step * CONTROL_DT
        super().__init__()

    def reset(self, seed: int) -> dict:
        return super().reset(seed)

    @property
    def task(self) -> str:
        return super().task if self.data.time + 1e-9 >= self._sentence_time else ""

    def _obs(self) -> dict:
        obs = super()._obs()
        if not obs["task"]:
            obs["target_tray"] = ""
        return obs


class SortTeleop(Teleop):
    """Foundation hand tracking and clutch with the sorting workspace and IK."""

    def __init__(self, config: TeleopConfig = SORT_TELEOP_CONFIG) -> None:
        self._cfg = config
        self._arm = SortArmController()
        self.reset()


class SortAssist:
    """Gate the gripper close using the measured gripper and cube positions."""

    def __init__(self) -> None:
        self._zone = AssistConfig()
        self.reset()

    def reset(self) -> None:
        self._holding = False
        self.fired = 0

    def update(self, out: TeleopOutput, *, ee: np.ndarray, cube: np.ndarray) -> TeleopOutput:
        near = (np.linalg.norm(ee[:2] - grasp_point(cube)[:2]) < self._zone.radius_m
                and ee[2] < self._zone.max_start_z)
        requested = out.joint_targets[5] == GRIPPER_CLOSED
        active = requested and near and not self._holding
        self.fired += int(active)
        self._holding = requested and (self._holding or near)
        q = out.joint_targets.copy()
        q[5] = GRIPPER_CLOSED if self._holding else GRIPPER_OPEN
        return replace(out, joint_targets=q,
                       info={**out.info, "assist": "active" if active else "ready" if near else "off"})


def _synthetic_frames(env: ScheduledSortEnv, steps: int):
    """Encode the scripted Cartesian path as clutch-relative hand frames."""
    expert = SortExpert()
    start = env.ee_position()
    obs = {"cube_pose": env.cube_pose(), "target_tray": env.target_tray}
    for step in range(steps):
        target, grip = (start, GRIPPER_OPEN) if step == 0 else expert._waypoint(obs)
        dx, dy, dz = target - start
        image = np.full((21, 3), 0.5)
        image[:, 0] += dy / SORT_TELEOP_CONFIG.gain_y
        image[:, 1] -= dz / SORT_TELEOP_CONFIG.gain_z
        yield HandFrame(step * CONTROL_DT, image, None, True, grip == GRIPPER_CLOSED, dx)


class SortDisplay(Display):
    """The foundation's window with a main camera that clears the sorting cell's wall.

    The foundation's "behind the arm" camera (elevation -58, distance 0.75) looks at the sorting cell through its near
    wall, so the lower half of the main pane was a flat grey wall. This one sits higher and further back and shows the
    trays, the arm and all four objects (checked by rendering, see tests/test_sort_teleop.py).
    """

    MAIN_VIEW = (0.0, -68.0, 0.9, (0.20, 0.02, 0.02))      # azimuth, elevation, distance, look-at

    def __init__(self, env) -> None:
        super().__init__(env)
        azimuth, elevation, distance, look = self.MAIN_VIEW
        camera = self._cams["main"]
        camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
        camera.lookat[:] = look


@contextmanager
def _webcam_frames(env: ScheduledSortEnv, attempt_secs: float, device: int = 0, size: tuple[int, int] = (640, 480),
                   *, pinch_close: bool = False):
    import cv2
    from teleop_il import live
    with ExitStack() as cleanup:
        try:
            tracker = live.HandTracker(model_path=live.MODEL_PATH)
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError(f"{live.MODEL_PATH}: {error}") from error
        cleanup.callback(tracker.close)
        camera = live.LatestFrameCamera(live.Camera(device=device, width=size[0], height=size[1]))
        cleanup.callback(camera.close)
        live.plain_letter_keys()
        display = SortDisplay(env)
        cleanup.callback(display.close)
        cleanup.callback(cv2.destroyAllWindows)
        running, last_ms = True, -1

        def frames(env, steps):
            nonlocal running, last_ms
            state = {"engaged": False, "key_closed": False, "forward": 0.0}
            start = time.monotonic()
            deadline = start + attempt_secs
            for step in range(steps):
                time.sleep(max(0.0, start + step * CONTROL_DT - time.monotonic()))
                if time.monotonic() >= deadline:
                    return
                ok, image = camera.read()
                now = time.monotonic()
                last_ms = max(last_ms + 1, int(now * 1000))
                result = tracker.detect(image, last_ms) if ok else None
                gripper_line = "Close requested" if state["key_closed"] else "Gripper open"
                if pinch_close:
                    gripper_line = "Pinch thumb and index to close"
                lines = [env.task, f"{max(0.0, deadline - now):.1f} s left",
                         "SPACE clutch  G gripper  W/S forward/back  Q quit",
                         "Clutch engaged" if state["engaged"] else "Clutch released",
                         gripper_line]
                cv2.imshow("Sort teleop", display.compose(image if ok else None, lines))
                key = cv2.waitKey(1) & 0xFF
                if key not in (ord("r"), ord("R"), ord("n"), ord("N")):
                    running = live.apply_key(key, state, None)
                if not running or time.monotonic() >= deadline:
                    return
                t = now - start
                if result is None:
                    yield HandFrame(t, None, None, state["engaged"], state["key_closed"], state["forward"])
                else:
                    yield live.landmarks_to_frame(t, result, state["engaged"], state["key_closed"], state["forward"])

        yield frames, lambda: running


def _teleop_outputs(env, teleop, assist, frames):
    for frame in frames:
        out = teleop.update(frame)
        yield assist.update(out, ee=env.ee_position(), cube=env.cube_position())


def _record_attempt(env, seed: int, outputs, source: str, drop_lost: bool = False) -> Episode | None:
    initial = {key: value for key, value in env.snapshot().items() if key != "target_tray"}
    rows = []
    for out in outputs:
        rows.append((float(env.data.time), env.data.qpos.copy(), env.data.qvel.copy(),
                     out.joint_targets.copy(), env.cube_pose(), out.tracking_lost,
                     out.info.get("assist") == "active"))
        env.step(out.joint_targets)
        if env.success() and env.is_sorted():
            if out.flagged and drop_lost:    # the foundation's recorder drops these; kept by default for a narrow webcam
                print(f"seed {seed}: the hand was out of view for more than "
                      f"{TeleopConfig().lost_after_s:g} s, attempt dropped", flush=True)
                return None
            t, qpos, qvel, actions, cube, tracking, assist = (np.array(col) for col in zip(*rows, strict=True))
            fired = int(assist.sum())
            return Episode(seed=seed, source=f"{source}+assist" if fired else source, success=True,
                           flagged=out.flagged, assist_fired=fired, initial_state=initial, time=t, qpos=qpos,
                           qvel=qvel, joint_targets=actions, cube_pose=cube, tracking_lost=tracking,
                           assist_active=assist)
    if rows:
        cube = np.array([row[4][:3] for row in rows])
        centre = np.array(TRAYS[env.target_tray].center_xy)
        offset_mm = 1_000 * float(np.linalg.norm(cube[-1, :2] - centre))
        print(f"seed {seed}: not sorted after {len(rows)} steps: cube highest {cube[:, 2].max():.3f} m "
              f"(on the table 0.024 m), ended {offset_mm:.0f} mm from the {env.target_tray} tray centre", flush=True)
    return None


def _previous_seeds(out: Path) -> set[int]:
    used = set()
    for path in sorted(out.glob(f"*-sort-teleop/dataset/{MANIFEST}")):
        try:
            manifest = json.loads(path.read_text())
        except (OSError, ValueError, RecursionError) as error:
            raise ValueError(f"{path}: {error}") from error
        attempts = manifest.get("attempted_seeds") if isinstance(manifest, dict) else None
        if (not isinstance(attempts, list)
                or any(type(seed) is not int or seed not in HUMAN_SORT_SEEDS for seed in attempts)
                or len(set(attempts)) != len(attempts)):
            raise ValueError(f"{path}: expected a list of distinct attempted human seeds")
        used.update(attempts)
    return used


def _seeds_for_tray(env: ScheduledSortEnv, tray: str, episodes: int, used: set[int]) -> list[int]:
    seeds = []
    for seed in HUMAN_SORT_SEEDS:
        if seed in used:
            continue
        env.reset(seed)
        if env.target_tray == tray:
            seeds.append(seed)
            if len(seeds) == episodes:
                return seeds
    raise ValueError(f"{tray} has only {len(seeds)} available human seeds for {episodes} attempts")


def _record(env, seeds, frames, steps, args, running=lambda: True) -> None:
    suffix = "sort-teleop-dry-run" if args.dry_run else "sort-teleop"
    folder = new_run_folder(args.out, suffix)
    writer = DatasetWriter(folder / "dataset")
    config = replace(SORT_TELEOP_CONFIG, gain_y=SORT_TELEOP_CONFIG.gain_y * args.gain_scale,
                     gain_z=SORT_TELEOP_CONFIG.gain_z * args.gain_scale, pinch_closes_gripper=args.pinch_close)
    teleop, assist = SortTeleop(config), SortAssist()
    source = "synthetic" if args.dry_run else "human"
    kept = 0
    attempted = []
    print(f"recording to {folder}", flush=True)
    try:
        for seed in seeds:
            if not running():
                break
            attempted.append(seed)
            env.reset(seed)
            teleop.reset()
            assist.reset()
            episode = _record_attempt(env, seed, _teleop_outputs(env, teleop, assist, frames(env, steps)), source,
                                 args.drop_lost_tracking)
            if episode is not None:
                writer.add(episode)
                kept += 1
            label = "assist used" if assist.fired else "no assist"
            print(f"seed {seed}: {'kept' if episode is not None else 'failed'} ({label})", flush=True)
    finally:                         # Ctrl-C or a crash must not lose the kept episodes or reuse the seeds shown
        writer.close({"task": "sort", "tray": args.tray, "dry_run": args.dry_run, "attempted_seeds": attempted})
    print(f"kept {kept} of {len(attempted)}")


def _parse_size(text: str) -> tuple[int, int]:
    parts = text.lower().split("x")
    if len(parts) != 2 or not all(part.isdigit() for part in parts) or not all(160 <= int(part) <= 4096 for part in parts):
        raise ValueError(f"--camera-size must look like 1280x720 (each side 160 to 4096), got {text!r}")
    return int(parts[0]), int(parts[1])


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main(argv=None) -> int:
    parser = _ArgumentParser(prog="rll.sort_teleop", description=__doc__)
    record = parser.add_subparsers(dest="command", required=True).add_parser("record")
    record.add_argument("--attempt-secs", required=True, type=float)
    record.add_argument("--tray", required=True, choices=TRAYS)
    record.add_argument("--dry-run", action="store_true", help="use synthetic hand frames")
    record.add_argument("--pinch-close", action="store_true", help="let a thumb-index pinch request a gripper close")
    record.add_argument("--out", type=Path, default=Path("runs"), help="parent of the new run folder")
    record.add_argument("--gain-scale", type=float, default=1.0,
                        help="multiply the hand-to-arm gains (sideways and up): a smaller hand movement covers the workspace")
    record.add_argument("--drop-lost-tracking", action="store_true",
                        help="drop attempts where the hand was out of view for more than 0.3 s while the clutch was engaged")
    record.add_argument("--camera-device", type=int, default=0, help="webcam number, /dev/videoN (default: %(default)s)")
    record.add_argument("--camera-size", default="640x480", help="webcam picture size WxH; a larger size can show more of the room")
    record.add_argument("--episodes", type=int, default=5, help="number of attempts (default: %(default)s)")
    try:
        args = parser.parse_args(argv)
        steps = args.attempt_secs * CONTROL_HZ
        if not math.isfinite(steps) or steps < 1:
            raise ValueError(f"--attempt-secs must be finite and at least {CONTROL_DT:g}")
        args.camera_size = _parse_size(args.camera_size)
        if args.camera_device < 0:
            raise ValueError("--camera-device must not be negative")
        if not math.isfinite(args.gain_scale) or not 0.5 <= args.gain_scale <= 4.0:
            raise ValueError("--gain-scale must be between 0.5 and 4")
        if args.episodes < 1:
            raise ValueError("--episodes must be positive")
        used = set() if args.dry_run else _previous_seeds(args.out)
        env = ScheduledSortEnv()
        seeds = _seeds_for_tray(env, args.tray, args.episodes, used)
        if args.dry_run:
            _record(env, seeds, _synthetic_frames, int(steps), args)
        else:
            with _webcam_frames(env, args.attempt_secs, args.camera_device, args.camera_size,
                                pinch_close=args.pinch_close) as (frames, running):
                _record(env, seeds, frames, int(steps), args, running)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"FAIL: {' '.join(str(error).splitlines())}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
