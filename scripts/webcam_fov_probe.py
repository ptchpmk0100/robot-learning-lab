"""Does the webcam show more of the scene at another resolution? Diagnosis only.

    env -u PYTHONPATH uv run python scripts/webcam_fov_probe.py [--device 0]

Close the recorder first: a webcam cannot be shared. For each of several resolutions it asks the camera for that size (MJPG, as the
recorder does), grabs a frame after a short warm-up, and writes one image per size plus a side-by-side sheet into a NEW
runs/<UTC>-webcam-probe/ folder. It prints the size the camera really delivered and its zoom setting. Hold your open hand at arm's
length in front of the camera while it runs: the size where the most of the room and your hand is visible gives the widest view.
Exits 1 with one FAIL line if the camera cannot be opened.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

SIZES = ((640, 480), (800, 600), (1280, 720), (1280, 960), (1920, 1080))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        import cv2
        import numpy as np

        from rll.run_folder import new_run_folder

        folder = new_run_folder(Path("runs"), "webcam-probe")
        tiles = []
        for width, height in SIZES:
            cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
            if not cap.isOpened():
                raise RuntimeError(f"cannot open /dev/video{args.device} (is the recorder still running?)")
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            time.sleep(0.5)
            frame = None
            for _ in range(15):
                ok, image = cap.read()
                frame = image if ok else frame
            got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            zoom = cap.get(cv2.CAP_PROP_ZOOM)
            cap.release()
            if frame is None:
                print(f"asked {width}x{height}: no frame")
                continue
            print(f"asked {width}x{height}: got {got[0]}x{got[1]}, zoom property {zoom}")
            cv2.imwrite(str(folder / f"{width}x{height}.png"), frame)
            tile = cv2.resize(frame, (480, int(480 * frame.shape[0] / frame.shape[1])))
            cv2.putText(tile, f"{width}x{height}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            tiles.append(tile)
        if not tiles:
            raise RuntimeError("the camera returned no frame at any size")
        rows = max(t.shape[0] for t in tiles)
        sheet = np.hstack([np.pad(t, ((0, rows - t.shape[0]), (0, 0), (0, 0))) for t in tiles[:3]])
        if len(tiles) > 3:
            second = np.hstack([np.pad(t, ((0, rows - t.shape[0]), (0, 0), (0, 0))) for t in tiles[3:]])
            sheet = np.vstack([sheet, np.pad(second, ((0, 0), (0, sheet.shape[1] - second.shape[1]), (0, 0)))])
        cv2.imwrite(str(folder / "sheet.png"), sheet)
        print(f"wrote {folder / 'sheet.png'}")
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"FAIL: {type(error).__name__}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
