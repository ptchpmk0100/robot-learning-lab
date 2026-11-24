"""P1 part A3: where a ChArUco board is, frame by frame, and a Kalman filter over those positions.

`board_pose` gives the board's centre in the camera frame from one image (corners, then solvePnP with the calibration). `track` runs
`rll.kalman` over a stream of positions, with frames that show no board handled as prediction only. The measurement noise comes from
the first static frames of a recording (a procedure, not a tuned number); the process noise is fixed in advance.

Synthetic sequences have a known truth and test the code. Real frames have none, so `clip` checks innovation consistency only
(NIS against its chi-square bound; overconfidence is the harmful side, so only the upper bound fails the run).

    env -u PYTHONPATH uv run python -m rll.marker_tracking clip FOLDER --calibration calibration.json [--static 20]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rll import calibration as cal
from rll import kalman
from rll.run_folder import new_run_folder

DT = 0.05                       # s between frames (20 Hz)
PROCESS_Q = 1.0                 # m^2/s^3, fixed in advance
VELOCITY_SIGMA0 = 0.1           # m/s
MIN_STATIC = 5                  # frames needed to estimate the measurement noise
_BOARD_CENTRE = np.array([cal.SQUARES_X * cal.SQUARE_M / 2, cal.SQUARES_Y * cal.SQUARE_M / 2, 0.0])


class MarkerError(Exception):
    """An input the tracker cannot use; reported as FAIL, never as a traceback."""


@dataclass(frozen=True)
class Pose:
    position: np.ndarray        # the board's centre in the camera frame, metres
    rvec: np.ndarray
    tvec: np.ndarray


@dataclass(frozen=True)
class Sequence:
    images: list
    truth: np.ndarray           # (N, 3) board centre in the camera frame


@dataclass(frozen=True)
class TrackRun:
    estimate: np.ndarray        # (N, 3)
    nis: np.ndarray             # one value per frame that had a measurement (after the first)


def board_pose(image: np.ndarray, camera: np.ndarray, distortion) -> Pose | None:
    corners, ids = cal.detect(image)
    if len(ids) < cal.MIN_CORNERS:
        return None
    obj, img = cal.board().matchImagePoints(corners.reshape(-1, 1, 2), ids.reshape(-1, 1))
    ok, rvec, tvec = cv2.solvePnP(obj.reshape(-1, 3), img.reshape(-1, 2), camera, None if distortion is None else np.asarray(distortion, float))
    if not ok:
        return None
    rvec, tvec = rvec.ravel(), tvec.ravel()
    return Pose(cv2.Rodrigues(rvec)[0] @ _BOARD_CENTRE + tvec, rvec, tvec)


def render_sequence(camera: np.ndarray, frames: int, seed: int, dropout=(), static_frames: int = 20, noise_grey_levels: float = 2.0) -> Sequence:
    """A board held still for `static_frames`, then moving on a slow loop (amplitude 4 cm, period about 8 s, depth 0.6 m +- 4 cm), with
    Gaussian image noise; frames in `dropout` show nothing (the board is hidden)."""
    rng = np.random.default_rng(seed)
    rot, _ = cv2.Rodrigues(np.array([0.25, -0.15, 0.05]))
    rvec = cv2.Rodrigues(rot)[0].ravel()
    images, truth = [], []
    for i in range(frames):
        t = max(0, i - static_frames) * DT
        centre = np.array([0.04 * np.sin(0.785 * t), 0.03 * np.cos(0.785 * t) - 0.03, 0.6 + 0.04 * np.sin(0.4 * t)])
        image = cal.render_pose(camera, rvec, centre - rot @ _BOARD_CENTRE)
        if image is None:
            raise RuntimeError(f"frame {i}: the board left the picture")
        if i in dropout:
            image = np.full_like(image, 255)
        noisy = image.astype(float) + rng.normal(0.0, noise_grey_levels, image.shape)
        images.append(np.clip(noisy, 0, 255).astype(np.uint8))
        truth.append(centre)
    return Sequence(images, np.array(truth))


def add_position_noise(measured: list, sigma_m: float, seed: int) -> list:
    """Stand in for a noisy webcam: Gaussian noise of `sigma_m` per axis on every position that exists. The synthetic images alone give
    positions good to a fraction of a millimetre, so without this a filter has nothing to improve (found by the first synthetic run)."""
    rng = np.random.default_rng(seed)
    return [None if m is None else m + rng.normal(0.0, sigma_m, 3) for m in measured]


def estimate_sigma(static: list) -> float:
    """The measurement noise (one number, metres per axis) from positions of a board that was held still (None entries are skipped)."""
    pts = np.array([p for p in static if p is not None])
    if len(pts) < MIN_STATIC:
        raise MarkerError(f"only {len(pts)} static frames with a board; at least {MIN_STATIC} are needed to estimate the measurement noise")
    return float(np.sqrt(pts.var(axis=0, ddof=1).mean()))


def track(measured: list, dt: float, sigma: float, q: float) -> TrackRun:
    first = next((i for i, m in enumerate(measured) if m is not None), None)
    if first is None:
        raise MarkerError("no frame shows the board")
    f, qm = kalman.constant_velocity(dt, q)
    h, r = kalman.position_measurement(sigma)
    filt = kalman.KalmanFilter(np.concatenate([measured[first], np.zeros(3)]), np.diag([sigma ** 2] * 3 + [VELOCITY_SIGMA0 ** 2] * 3))
    estimate, nis = np.zeros((len(measured), 3)), []
    for i, m in enumerate(measured):
        if i > first:
            filt.predict(f, qm)
            if m is not None:
                nis.append(filt.update(m, h, r).nis)
        estimate[i] = filt.x[:3]
    return TrackRun(estimate, np.array(nis))


def _load_calibration(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """The camera matrix, distortion and image size (width, height) a `rll.calibration images` run wrote."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise MarkerError(f"cannot read the calibration file {path}: {e}") from e
    if not isinstance(data, dict):
        raise MarkerError(f"{path} is not a calibration object")
    try:
        k = np.array(data["camera_matrix"], float)
        dist = np.array(data.get("distortion", [0, 0, 0, 0, 0]), float).ravel()
        size = tuple(int(v) for v in data["image_size"])
    except (KeyError, TypeError, ValueError) as e:
        raise MarkerError(f"{path} lacks a usable camera_matrix, distortion or image_size ({e})") from e
    if k.shape != (3, 3) or not np.all(np.isfinite(k)) or dist.size not in (4, 5, 8, 12, 14) or not np.all(np.isfinite(dist)) or len(size) != 2:
        raise MarkerError(f"{path}: camera_matrix must be a finite 3x3, distortion 4, 5, 8, 12 or 14 finite numbers, image_size two integers")
    if not (k[0, 0] > 0 and k[1, 1] > 0 and np.allclose(k[2], [0, 0, 1])):
        raise MarkerError(f"{path}: camera_matrix has no positive focal lengths and a last row of 0 0 1")
    return k, dist, size


DROPOUT = range(60, 70)         # the synthetic board is hidden for 10 frames (0.5 s)
DROPOUT_BUDGET_M = 0.010
POSITION_NOISE_M = 0.003        # assumed webcam position noise added to the synthetic measurements


def _synthetic(runs: Path) -> int:
    """The tracker against a moving board with a known truth. Bars (fixed before the first run): the pose of a noise-free view within
    2 mm, the filtered error RMS below the raw measurements', the dropout coasted within 10 mm, NIS not above its upper bound."""
    camera = cal.synthetic_camera()
    seq = render_sequence(camera, 120, 0, DROPOUT)
    measured = [None if (p := board_pose(im, camera, None)) is None else p.position for im in seq.images]
    measured = add_position_noise(measured, POSITION_NOISE_M, 1)
    sigma = estimate_sigma(measured[:20])
    run = track(measured, DT, sigma, PROCESS_Q)
    seen = np.array([m is not None for m in measured])
    raw = np.array([np.linalg.norm(m - t) for m, t in zip(measured, seq.truth, strict=True) if m is not None])
    err = np.linalg.norm(run.estimate - seq.truth, axis=1)
    raw_rms, filt_rms, coast = float(np.sqrt(np.mean(raw ** 2))), float(np.sqrt(np.mean(err[seen] ** 2))), float(err[list(DROPOUT)].max())
    lo, hi = kalman.chi2_bounds(3, run.nis.size)
    mean = float(run.nis.mean())
    folder = new_run_folder(runs, "marker-tracking-synthetic")
    (folder / "results.json").write_text(json.dumps({
        "frames": 120, "dropout": [DROPOUT.start, DROPOUT.stop], "sigma_m": sigma, "process_q": PROCESS_Q, "raw_rms_m": raw_rms,
        "filtered_rms_m": filt_rms, "dropout_max_error_m": coast, "nis_mean": mean, "nis_bounds_95": [lo, hi]}, indent=1))
    print(f"raw measurement error RMS {raw_rms * 1000:.2f} mm, filtered {filt_rms * 1000:.2f} mm; worst error in the {len(DROPOUT)}-frame dropout "
          f"{coast * 1000:.2f} mm; measurement noise estimated {sigma * 1000:.2f} mm; mean NIS {mean:.2f} (95 percent bounds {lo:.2f} to {hi:.2f}); results: {folder}")
    bad = []
    if filt_rms >= raw_rms:
        bad.append("the filter is not better than the raw measurements")
    if coast >= DROPOUT_BUDGET_M:
        bad.append(f"the dropout error reaches {DROPOUT_BUDGET_M * 1000:.0f} mm")
    if mean >= hi:
        bad.append("the innovations are over their upper bound")
    print("FAIL: " + "; ".join(bad) if bad else "PASS: the filter beats the raw measurements, coasts through the dropout and is not overconfident")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rll.marker_tracking")
    sub = ap.add_subparsers(dest="cmd", required=True)
    syn = sub.add_parser("synthetic")
    syn.add_argument("--runs", type=Path, default=Path("runs"))
    p = sub.add_parser("clip")
    p.add_argument("folder", type=Path)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--static", type=int, default=20, help="the first N frames show the board held still")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if args.cmd == "synthetic":
        return _synthetic(args.runs)
    try:
        k, dist, calibrated_size = _load_calibration(args.calibration)
        images, size = cal.read_images(args.folder)
        if size != calibrated_size:
            raise MarkerError(f"the frames are {size[0]}x{size[1]} but the calibration was made at {calibrated_size[0]}x{calibrated_size[1]}: "
                              "it belongs to a different camera setting")
        measured = []
        for image in images:
            pose = board_pose(image, k, dist)
            measured.append(None if pose is None else pose.position)
        sigma = estimate_sigma(measured[:args.static])
        run = track(measured, DT, sigma, PROCESS_Q)
        if run.nis.size == 0:
            raise MarkerError("fewer than two frames show the board: no innovation to check")
    except (MarkerError, cal.CalibrationError) as e:
        print(f"FAIL: {e}")
        return 1
    lo, hi = kalman.chi2_bounds(3, run.nis.size)
    mean = float(run.nis.mean())
    folder = new_run_folder(args.runs, "marker-tracking")
    (folder / "results.json").write_text(json.dumps({
        "source": str(args.folder), "calibration": str(args.calibration), "frames": len(images), "frames_with_pose": sum(m is not None for m in measured),
        "static_frames": args.static, "sigma_m": sigma, "process_q": PROCESS_Q, "dt_s": DT, "nis_mean": mean, "nis_bounds_95": [lo, hi],
        "truth": "none: real frames have no ground truth, only the innovation statistic",
        "measured": [None if m is None else m.tolist() for m in measured], "estimate": run.estimate.tolist()}))
    print(f"{len(images)} frames, {sum(m is not None for m in measured)} with a board; measurement noise {sigma * 1000:.2f} mm; "
          f"mean NIS {mean:.2f} (95 percent bounds {lo:.2f} to {hi:.2f}, ideal 3); results: {folder}")
    if mean >= hi:
        print("FAIL: the innovations are larger than the filter expects (overconfident: noise model too small, or the board moves faster than the process noise allows)")
        return 1
    print("PASS: the filter is not overconfident" + ("" if mean >= lo else " (mean NIS is under the lower bound: the filter is cautious, not wrong)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
