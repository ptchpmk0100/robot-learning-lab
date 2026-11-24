"""P1 part B helper: take the webcam photos for calibration and record the clip for marker tracking, both as PNG files in a NEW folder
under runs/ at 640x480 (the two steps must use the same image size). Tests use a fake camera; the real webcam is only opened by you.

    env -u PYTHONPATH uv run python -m rll.webcam photos              # window with the live picture; SPACE saves a photo (only if the board is seen), Q quits
    env -u PYTHONPATH uv run python -m rll.webcam clip                # 3 s countdown, then 10 s of frames at 20 per second
    env -u PYTHONPATH uv run python -m rll.webcam photos --camera 1   # use another camera (0 is the first one)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from rll import calibration as cal
from rll.run_folder import new_run_folder

WIDTH, HEIGHT = 640, 480
GOOD_CORNERS = 12                       # a photo with at least this many board corners is a good one


class WebcamError(Exception):
    """The camera cannot be used; reported as FAIL, never as a traceback."""


def open_camera(factory, index: int):
    cam = factory(index)
    if not cam.isOpened():
        cam.release()
        raise WebcamError(f"cannot open camera {index}: is it plugged in, and is another program using it?")
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    got = (round(cam.get(cv2.CAP_PROP_FRAME_WIDTH)), round(cam.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if got != (WIDTH, HEIGHT):
        cam.release()
        raise WebcamError(f"the camera gives {got[0]}x{got[1]} and will not give {WIDTH}x{HEIGHT}; photos and clip must share one size")
    return cam


def new_photo_folder(runs: Path) -> Path:
    return new_run_folder(runs, "webcam-photos")


def board_status(frame) -> str:
    n = len(cal.detect(frame)[1])
    if n < cal.MIN_CORNERS:
        return "board not seen"
    return f"board seen: {n} corners" + (" (good photo)" if n >= GOOD_CORNERS else " (move closer or turn it towards the camera)")


def save_photo(folder: Path, frame, index: int) -> Path | None:
    """Save the frame as p<index>.png if the board is seen in it; None (nothing saved) if not."""
    if len(cal.detect(frame)[1]) < cal.MIN_CORNERS:
        return None
    path = folder / f"p{index:03d}.png"
    cv2.imwrite(str(path), frame)
    return path


def record_clip(cam, runs: Path, seconds: float, fps: int, countdown_s: float, now=time.monotonic, sleep=time.sleep) -> Path:
    folder = new_run_folder(runs, "webcam-clip")
    total, period = round(seconds * fps), 1.0 / fps
    try:
        for left in range(int(countdown_s), 0, -1):
            print(f"starting in {left}... hold the board STILL for the first 2 seconds, then move it slowly", flush=True)
            sleep(1.0)
        print("recording", flush=True)
        saved, next_t = 0, now()
        while saved < total:
            ok, frame = cam.read()
            if not ok or frame is None:
                raise WebcamError(f"the camera stopped giving frames after {saved} of {total}")
            t = now()
            if t >= next_t:
                cv2.imwrite(str(folder / f"f{saved:03d}.png"), frame)
                saved += 1
                next_t += period
            else:
                sleep(min(next_t - t, 0.01))
    finally:
        cam.release()
    return folder


def _photos(cam, runs: Path) -> int:
    folder = new_photo_folder(runs)
    print("SPACE saves a photo (only when the board is seen), Q quits. Take 10 to 20 photos: near and far, tilted left, right, up and down.")
    saved = 0
    try:
        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                raise WebcamError("the camera stopped giving frames")
            shown = frame.copy()
            text = f"{board_status(frame)} | saved {saved} | SPACE save, Q quit"
            cv2.putText(shown, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if "seen:" in text else (0, 0, 255), 2)
            cv2.imshow("webcam photos", shown)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key == ord(" "):
                path = save_photo(folder, frame, saved)
                print(f"saved {path.name}" if path else "board not seen: nothing saved", flush=True)
                saved += path is not None
    finally:
        cam.release()
        cv2.destroyAllWindows()
    print(f"{saved} photos in {folder}" + ("" if saved >= cal.MIN_VIEWS else f" (fewer than {cal.MIN_VIEWS}: take more before calibrating)"))
    print(f"next: env -u PYTHONPATH uv run python -m rll.calibration images {folder}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rll.webcam")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("photos", "clip"):
        p = sub.add_parser(name)
        p.add_argument("--camera", type=int, default=0)
        p.add_argument("--runs", type=Path, default=Path("runs"))
        if name == "clip":
            p.add_argument("--seconds", type=float, default=10.0)
            p.add_argument("--fps", type=int, default=20)
            p.add_argument("--countdown", type=float, default=3.0)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        cam = open_camera(cv2.VideoCapture, args.camera)
        if args.cmd == "photos":
            return _photos(cam, args.runs)
        folder = record_clip(cam, args.runs, args.seconds, args.fps, args.countdown)
    except (WebcamError, cv2.error) as e:
        print(f"FAIL: {e}")
        return 1
    print(f"{round(args.seconds * args.fps)} frames in {folder}")
    print(f"next: env -u PYTHONPATH uv run python -m rll.marker_tracking clip {folder} --calibration <the calibration.json from the photos step> --static 40")
    return 0


if __name__ == "__main__":
    sys.exit(main())
