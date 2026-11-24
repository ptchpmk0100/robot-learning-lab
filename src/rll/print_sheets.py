"""The sheets to print once: the ChArUco board (P1) and the 10 cm marks for the F1 ruler check.

The ruler check of ticket 05 (README, Teleop quality) needs two marks exactly 10 cm apart on the desk for each axis; the last attempt failed partly
because the ruler was held in the hand and moved. This sheet is taped to the desk instead: an L of two 100 mm lines from a start cross to a cross
to the right (left-right strokes) and a cross above (up-down strokes). Printed at 'Actual size' on A4 landscape it is 100 mm to within the printer; measure it once.

    env -u PYTHONPATH uv run python -m rll.print_sheets pack       # a new runs/<stamp>-print-pack with both PDFs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rll import calibration as cal
from rll.run_folder import new_run_folder

MM = 72 / 25.4
ORIGIN_MM = (60.0, 50.0)            # the start cross, from the lower left corner of the A4 landscape page
SPAN_MM = 100.0                     # the distance the ruler check needs
ARM_MM = 5.0                        # each cross arm, either side of its centre


def _cross(x: float, y: float) -> str:
    a = ARM_MM * MM
    return f"{x - a:.3f} {y:.3f} m {x + a:.3f} {y:.3f} l S {x:.3f} {y - a:.3f} m {x:.3f} {y + a:.3f} l S"


def write_marks_pdf(path: Path) -> Path:
    ox, oy = ORIGIN_MM[0] * MM, ORIGIN_MM[1] * MM
    rx, uy = ox + SPAN_MM * MM, oy + SPAN_MM * MM
    # the three comment-like words are read by the test; they are text in the content stream, drawn nowhere
    content = "\n".join([
        f"% ORIGIN {ox:.4f} {oy:.4f}", f"% RIGHT {rx:.4f} {oy:.4f}", f"% UP {ox:.4f} {uy:.4f}",
        "0.6 w 0 G",
        f"{ox:.3f} {oy:.3f} m {rx:.3f} {oy:.3f} l S", f"{ox:.3f} {oy:.3f} m {ox:.3f} {uy:.3f} l S",
        _cross(ox, oy), _cross(rx, oy), _cross(ox, uy),
        "BT /F1 12 Tf", f"{ox + 8 * MM:.3f} {oy + 8 * MM:.3f} Td (START: put the hand here, press 1 / 3) Tj ET",
        "BT /F1 12 Tf", f"{rx - 20 * MM:.3f} {oy - 12 * MM:.3f} Td (RIGHT mark: 10 cm from START, press 2) Tj ET",
        "BT /F1 12 Tf", f"{ox + 10 * MM:.3f} {uy + 1 * MM:.3f} Td (UP mark: 10 cm above START, press 4) Tj ET",
        "BT /F1 10 Tf", f"{ox + 110 * MM:.3f} {oy + 60 * MM:.3f} Td (Tape this sheet flat on the desk, in the webcam picture.) Tj ET",
        "BT /F1 10 Tf", f"{ox + 110 * MM:.3f} {oy + 52 * MM:.3f} Td (Print at Actual size. Check: the two lines are each 100 mm.) Tj ET",
    ]).encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {cal.A4_LANDSCAPE_PT[0]} {cal.A4_LANDSCAPE_PT[1]}] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".encode(),
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    Path(path).write_bytes(cal.assemble_pdf(objects))
    return Path(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rll.print_sheets")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    folder = new_run_folder(args.runs, "print-pack")
    board = cal.write_board_pdf(folder / "1_charuco_board_A4.pdf")
    marks = write_marks_pdf(folder / "2_ruler_marks_A4.pdf")
    print(f"print both files on A4 paper, landscape, scale set to 'Actual size' (not 'Fit to page'):\n  {board}\n  {marks}\n"
          "Then check with a ruler: one black square of the board is 40 mm; each of the two lines on the marks sheet is 100 mm.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
