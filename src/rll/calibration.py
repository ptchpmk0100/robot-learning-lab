"""P1 part A2: ChArUco camera calibration, tested on synthetic views and ready for the real webcam images.

A ChArUco board (printable PNG from `board`) is seen from several poses; its corners give the camera matrix and lens distortion and a
reprojection error in pixels (the roadmap bar is under 1 px). Because a real calibration has no ground truth, the pipeline is first run
on views rendered from a camera whose matrix is known (`synthetic`), and the recovered focal lengths and principal point are compared
with it. The synthetic views have no lens distortion and no blur, so passing them shows the code is right, not that a webcam will pass.

    env -u PYTHONPATH uv run python -m rll.calibration board                    # a new runs/<stamp>-charuco-board with the PNG to print
    env -u PYTHONPATH uv run python -m rll.calibration synthetic                # the pipeline against a known camera
    env -u PYTHONPATH uv run python -m rll.calibration images FOLDER            # calibrate from photographs of the printed board
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rll.run_folder import new_run_folder

SQUARES_X, SQUARES_Y = 7, 5
SQUARE_M, MARKER_M = 0.04, 0.03
PX_PER_SQUARE, MARGIN_PX = 100, 20
MIN_CORNERS = 6                  # a view with fewer detected board corners is not used
MIN_VIEWS = 10
RMS_BAR_PX = 1.0                 # the roadmap's bar for the reprojection error
FOCAL_TOLERANCE = 0.02           # synthetic check: fx, fy within 2 percent of the true camera
PRINCIPAL_TOLERANCE_PX = 5.0     # and the principal point within 5 px
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


class CalibrationError(Exception):
    """An input that cannot be calibrated from; reported as FAIL, never as a traceback."""


@dataclass(frozen=True)
class Calibration:
    rms_px: float
    camera_matrix: np.ndarray
    distortion: np.ndarray
    views_used: int
    image_size: tuple[int, int]


def board() -> cv2.aruco.CharucoBoard:
    return cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_M, MARKER_M, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))


def board_image() -> np.ndarray:
    size = (SQUARES_X * PX_PER_SQUARE + 2 * MARGIN_PX, SQUARES_Y * PX_PER_SQUARE + 2 * MARGIN_PX)
    return board().generateImage(size, marginSize=MARGIN_PX, borderBits=1)


PDF_MARGIN_PX = 5                # white margin of the printed picture (2 mm at 40 mm squares); the board itself starts 5 mm or more inside the A4 page
A4_LANDSCAPE_PT = (841.89, 595.28)


def assemble_pdf(objects: list[bytes]) -> bytes:
    """A PDF 1.4 file from its numbered objects (object 1 must be the catalog), with the cross-reference table."""
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def write_board_pdf(path: Path) -> Path:
    """The board as an A4 landscape PDF whose picture is placed at a stated size, so that printing it at 'Actual size' gives squares of SQUARE_M.
    (A PNG carries no physical size: a viewer prints it at 72 or 96 pixels per inch, which would give squares of 35 or 26 mm.)"""
    img = board().generateImage((SQUARES_X * PX_PER_SQUARE + 2 * PDF_MARGIN_PX, SQUARES_Y * PX_PER_SQUARE + 2 * PDF_MARGIN_PX), marginSize=PDF_MARGIN_PX, borderBits=1)
    h_px, w_px = img.shape
    pt_per_px = SQUARE_M * 1000 / PX_PER_SQUARE * 72 / 25.4
    w_pt, h_pt = w_px * pt_per_px, h_px * pt_per_px
    x_pt, y_pt = (A4_LANDSCAPE_PT[0] - w_pt) / 2, (A4_LANDSCAPE_PT[1] - h_pt) / 2
    data = zlib.compress(img.tobytes())
    content = f"q {w_pt:.4f} 0 0 {h_pt:.4f} {x_pt:.4f} {y_pt:.4f} cm /Im0 Do Q".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {A4_LANDSCAPE_PT[0]} {A4_LANDSCAPE_PT[1]}] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>".encode(),
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        f"<< /Type /XObject /Subtype /Image /Width {w_px} /Height {h_px} /ColorSpace /DeviceGray /BitsPerComponent 8 /Interpolate false "
        f"/Filter /FlateDecode /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream",
    ]
    out = assemble_pdf(objects)
    Path(path).write_bytes(out)
    return Path(path)


def synthetic_camera() -> np.ndarray:
    return np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])


def render_pose(camera: np.ndarray, rvec, tvec, size=(640, 480)) -> np.ndarray | None:
    """The board seen by an ideal camera at the pose (rvec, tvec) of the board's corner origin; None if it leaves the picture."""
    texture = board_image()
    w, h = SQUARES_X * SQUARE_M, SQUARES_Y * SQUARE_M
    corners3 = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], np.float32)
    inner = np.array([[MARGIN_PX, MARGIN_PX], [texture.shape[1] - MARGIN_PX, MARGIN_PX],
                      [texture.shape[1] - MARGIN_PX, texture.shape[0] - MARGIN_PX], [MARGIN_PX, texture.shape[0] - MARGIN_PX]], np.float32)
    pts, _ = cv2.projectPoints(corners3, np.asarray(rvec, float), np.asarray(tvec, float), camera, None)
    pts = pts.reshape(-1, 2).astype(np.float32)
    if pts[:, 0].min() < 10 or pts[:, 1].min() < 10 or pts[:, 0].max() > size[0] - 10 or pts[:, 1].max() > size[1] - 10:
        return None
    return cv2.warpPerspective(texture, cv2.getPerspectiveTransform(inner, pts), size, flags=cv2.INTER_LINEAR, borderValue=255)


def render_views(camera: np.ndarray, count: int, seed: int, size=(640, 480)) -> list[tuple[np.ndarray, tuple]]:
    """The board seen from `count` poses by an ideal camera `camera` (no distortion): (image, (rvec, tvec)) pairs."""
    rng = np.random.default_rng(seed)
    w, h = SQUARES_X * SQUARE_M, SQUARES_Y * SQUARE_M
    views = []
    while len(views) < count:
        rvec = rng.uniform(-0.5, 0.5, 3) + np.array([0.0, 0.0, rng.uniform(-0.3, 0.3)])
        # rotate about the board's own centre, then put that centre in front of the camera
        rot, _ = cv2.Rodrigues(rvec)
        t_world = np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.06), rng.uniform(0.45, 0.75)]) - rot @ np.array([w / 2, h / 2, 0.0])
        image = render_pose(camera, rvec, t_world, size)
        if image is not None:
            views.append((image, (rvec, t_world)))
    return views


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)


def detect(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board()).detectBoard(_gray(image))
    if corners is None or ids is None:
        return np.zeros((0, 2), np.float32), np.zeros(0, int)
    return corners.reshape(-1, 2), ids.reshape(-1)


def calibrate(images: list[np.ndarray], size: tuple[int, int], corner_noise_px: float = 0.0, seed: int = 0) -> Calibration:
    rng = np.random.default_rng(seed)
    obj, img = [], []
    for image in images:
        corners, ids = detect(image)
        if len(ids) < MIN_CORNERS:
            continue
        o, i = board().matchImagePoints(corners.reshape(-1, 1, 2), ids.reshape(-1, 1))
        i = i.reshape(-1, 2) + rng.normal(0.0, corner_noise_px, (len(i), 2)) if corner_noise_px else i.reshape(-1, 2)
        obj.append(o.reshape(-1, 3).astype(np.float32))
        img.append(i.astype(np.float32))
    if len(obj) < MIN_VIEWS:
        raise CalibrationError(f"only {len(obj)} usable views (at least {MIN_VIEWS} with {MIN_CORNERS} or more board corners each are needed)")
    rms, k, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    return Calibration(float(rms), k, dist.ravel(), len(obj), size)


def read_images(folder: Path) -> tuple[list[np.ndarray], tuple[int, int]]:
    """Every image file of a folder (8-bit, one image size), in name order, and that size (width, height). Anything else is a CalibrationError."""
    folder = Path(folder)
    if not folder.is_dir():
        raise CalibrationError(f"{folder} is not a folder")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise CalibrationError(f"{folder} holds no image files ({', '.join(sorted(IMAGE_SUFFIXES))})")
    images, size = [], None
    for path in files:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4)):
            raise CalibrationError(f"{path.name} cannot be read as an image")
        if image.dtype != np.uint8:
            raise CalibrationError(f"{path.name} is not 8-bit ({image.dtype}); save the photographs as ordinary 8-bit PNG or JPEG")
        here = (image.shape[1], image.shape[0])
        if size is not None and here != size:
            raise CalibrationError(f"{path.name} has size {here}, the first image has size {size}: one camera, one image size")
        size = here
        images.append(image)
    return images, size


def calibrate_folder(folder: Path) -> Calibration:
    images, size = read_images(folder)
    return calibrate(images, size)


def _write(folder: Path, result: Calibration, extra: dict) -> None:
    (folder / "calibration.json").write_text(json.dumps({
        "rms_px": result.rms_px, "camera_matrix": result.camera_matrix.tolist(), "distortion": result.distortion.tolist(),
        "views_used": result.views_used, "image_size": list(result.image_size),
        "board": {"squares": [SQUARES_X, SQUARES_Y], "square_m": SQUARE_M, "marker_m": MARKER_M, "dictionary": "DICT_5X5_100"}, **extra}, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rll.calibration")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("board", "synthetic", "images"):
        p = sub.add_parser(name)
        p.add_argument("--runs", type=Path, default=Path("runs"))
        if name == "images":
            p.add_argument("folder", type=Path)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if args.cmd == "board":
        folder = new_run_folder(args.runs, "charuco-board")
        cv2.imwrite(str(folder / "charuco_board.png"), board_image())
        pdf = write_board_pdf(folder / "charuco_board_A4.pdf")
        print(f"wrote {pdf} (print this one) and {folder / 'charuco_board.png'} (the same picture, no size inside): {SQUARES_X} x {SQUARES_Y} squares.\n"
              f"Print the PDF on A4 paper, landscape, with the scale set to 'Actual size' or '100%' (not 'Fit to page'). Then check one black square with a ruler: "
              f"it should measure {SQUARE_M * 1000:.0f} mm (the scale check the teleop quality section lacks)")
        return 0
    try:
        if args.cmd == "synthetic":
            truth = synthetic_camera()
            result = calibrate([v[0] for v in render_views(truth, 16, 0)], (640, 480))
            k = result.camera_matrix
            errors = {"fx_relative": abs(k[0, 0] - truth[0, 0]) / truth[0, 0], "fy_relative": abs(k[1, 1] - truth[1, 1]) / truth[1, 1],
                      "cx_px": abs(k[0, 2] - truth[0, 2]), "cy_px": abs(k[1, 2] - truth[1, 2])}
            bad = [f"{n} {v:.4g}" for n, v, bar in ((n, errors[n], b) for n, b in (
                ("fx_relative", FOCAL_TOLERANCE), ("fy_relative", FOCAL_TOLERANCE), ("cx_px", PRINCIPAL_TOLERANCE_PX), ("cy_px", PRINCIPAL_TOLERANCE_PX)))
                   if v >= bar]
            extra = {"truth_camera_matrix": truth.tolist(), "errors_against_truth": errors}
        else:
            result = calibrate_folder(args.folder)
            bad, extra = [], {"source": str(args.folder), "truth": "none: a real camera has no ground truth, only the reprojection error"}
    except CalibrationError as e:
        print(f"FAIL: {e}")
        return 1
    if result.rms_px >= RMS_BAR_PX:
        bad.append(f"reprojection error {result.rms_px:.3f} px is not under {RMS_BAR_PX} px")
    folder = new_run_folder(args.runs, "calibration" if args.cmd == "images" else "calibration-synthetic")
    _write(folder, result, extra)
    print(f"{result.views_used} views, reprojection error {result.rms_px:.3f} px, fx {result.camera_matrix[0, 0]:.1f} fy {result.camera_matrix[1, 1]:.1f} "
          f"cx {result.camera_matrix[0, 2]:.1f} cy {result.camera_matrix[1, 2]:.1f}; results: {folder}")
    if bad:
        print("FAIL: " + "; ".join(bad))
        return 1
    print("PASS: " + ("recovered camera equals the known one within the bars and the reprojection error is under 1 px" if args.cmd == "synthetic"
                      else "reprojection error under 1 px (a real camera has no ground truth to compare with)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
