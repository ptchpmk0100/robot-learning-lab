"""The sheets Khoi prints once: the ChArUco board (rll.calibration) and the 10 cm marks for the F1 ruler check (rll.print_sheets).
Sizes are checked from the numbers inside the PDF and, independently, from what a PDF renderer (poppler) draws."""
from __future__ import annotations

import re
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from rll import print_sheets as ps

MM = 72 / 25.4


def test_marks_pdf_is_an_a4_page_with_marks_exactly_100_mm_apart(tmp_path):
    path = ps.write_marks_pdf(tmp_path / "marks.pdf")
    raw = path.read_bytes()
    assert raw.startswith(b"%PDF-1.4") and raw.rstrip().endswith(b"%%EOF")
    media = [float(v) for v in re.search(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", raw).groups()]
    assert media == pytest.approx([841.89, 595.28])
    stream = raw[raw.index(b"stream\n") + 7:raw.index(b"\nendstream")].decode("latin-1")
    ox, oy = (float(v) for v in re.search(r"ORIGIN ([\d.]+) ([\d.]+)", stream).groups())
    rx, ry = (float(v) for v in re.search(r"RIGHT ([\d.]+) ([\d.]+)", stream).groups())
    ux, uy = (float(v) for v in re.search(r"UP ([\d.]+) ([\d.]+)", stream).groups())
    assert (rx - ox) / MM == pytest.approx(100.0, abs=0.01) and ry == pytest.approx(oy)
    assert (uy - oy) / MM == pytest.approx(100.0, abs=0.01) and ux == pytest.approx(ox)


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="needs pdftoppm (poppler)")
def test_marks_rendered_by_poppler_span_110_mm_each_way(tmp_path):
    """Independent check: at 254 dpi (10 px per mm) the horizontal line with its two crosses (arms 5 mm each side) spans 110 mm, the vertical the same."""
    pdf = ps.write_marks_pdf(tmp_path / "m.pdf")
    subprocess.run(["pdftoppm", "-r", "254", "-gray", "-png", "-singlefile", str(pdf), str(tmp_path / "page")], check=True)
    page = cv2.imread(str(tmp_path / "page.png"), cv2.IMREAD_GRAYSCALE)
    assert abs(page.shape[1] - 2970) <= 3 and abs(page.shape[0] - 2100) <= 3
    dark = page < 128
    rows = np.flatnonzero(dark.sum(axis=1) > 900)           # the long horizontal line: at least 90 mm of dark pixels in one row
    cols = np.flatnonzero(dark.sum(axis=0) > 900)
    assert rows.size and cols.size
    xs = np.flatnonzero(dark[rows[0]])
    ys = np.flatnonzero(dark[:, cols[0]])
    assert (xs.max() - xs.min() + 1) / 10 == pytest.approx(110.0, abs=1.0)
    assert (ys.max() - ys.min() + 1) / 10 == pytest.approx(110.0, abs=1.0)


def test_print_pack_command_writes_both_sheets_into_one_new_folder(tmp_path, capsys):
    assert ps.main(["pack", "--runs", str(tmp_path)]) == 0
    (folder,) = list(tmp_path.iterdir())
    assert (folder / "1_charuco_board_A4.pdf").exists() and (folder / "2_ruler_marks_A4.pdf").exists()
    out = capsys.readouterr().out
    assert "Actual size" in out and "1_charuco_board_A4.pdf" in out and "2_ruler_marks_A4.pdf" in out
    assert ps.main(["pack", "--runs", str(tmp_path)]) == 0 and len(list(tmp_path.iterdir())) == 2
