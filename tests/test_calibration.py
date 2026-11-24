"""P1 part A2: the ChArUco calibration pipeline, tested on synthetic views whose camera is known, plus the folder reader the real
webcam images will go through. Seams: `render_views`, `calibrate`, `calibrate_folder`, `main`."""
from __future__ import annotations

import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from rll import calibration as cal


@pytest.fixture(scope="module")
def views():
    return cal.render_views(cal.synthetic_camera(), count=16, seed=0)


def test_board_image_has_the_squares_it_claims():
    img = cal.board_image()
    assert img.dtype == np.uint8 and img.shape == (cal.SQUARES_Y * cal.PX_PER_SQUARE + 2 * cal.MARGIN_PX,
                                                    cal.SQUARES_X * cal.PX_PER_SQUARE + 2 * cal.MARGIN_PX)
    assert img.min() == 0 and img.max() == 255


def test_every_synthetic_view_shows_the_board(views):
    assert len(views) == 16
    for image, _pose in views:
        assert image.shape == (480, 640)
        corners, _ids = cal.detect(image)
        assert len(corners) >= 12


def test_synthetic_views_are_deterministic_and_seeded():
    a = cal.render_views(cal.synthetic_camera(), count=2, seed=3)
    b = cal.render_views(cal.synthetic_camera(), count=2, seed=3)
    c = cal.render_views(cal.synthetic_camera(), count=2, seed=4)
    np.testing.assert_array_equal(a[0][0], b[0][0])
    assert not np.array_equal(a[0][0], c[0][0])


def test_calibration_recovers_the_known_camera(views):
    truth = cal.synthetic_camera()
    result = cal.calibrate([v[0] for v in views], (640, 480))
    assert result.rms_px < cal.RMS_BAR_PX
    k = result.camera_matrix
    assert abs(k[0, 0] - truth[0, 0]) / truth[0, 0] < cal.FOCAL_TOLERANCE
    assert abs(k[1, 1] - truth[1, 1]) / truth[1, 1] < cal.FOCAL_TOLERANCE
    assert abs(k[0, 2] - truth[0, 2]) < cal.PRINCIPAL_TOLERANCE_PX and abs(k[1, 2] - truth[1, 2]) < cal.PRINCIPAL_TOLERANCE_PX


def test_noisy_corners_break_the_reprojection_bar(views):
    """Negative control: corners that are off by about 3 px must not pass the 1 px bar."""
    result = cal.calibrate([v[0] for v in views], (640, 480), corner_noise_px=3.0, seed=0)
    assert result.rms_px > cal.RMS_BAR_PX


def test_too_few_views_are_refused(views):
    with pytest.raises(cal.CalibrationError, match="views"):
        cal.calibrate([v[0] for v in views[:3]], (640, 480))


def _save(folder, views, names=None):
    folder.mkdir(exist_ok=True)
    for i, (img, _pose) in enumerate(views):
        cv2.imwrite(str(folder / (names[i] if names else f"v{i:02d}.png")), img)


def test_folder_calibration_passes_and_writes_a_new_run_folder(tmp_path, views, capsys):
    _save(tmp_path / "imgs", views)
    assert cal.main(["images", str(tmp_path / "imgs"), "--runs", str(tmp_path / "runs")]) == 0
    assert "PASS" in capsys.readouterr().out
    (folder,) = list((tmp_path / "runs").iterdir())
    out = json.loads((folder / "calibration.json").read_text())
    assert out["views_used"] == 16 and out["rms_px"] < cal.RMS_BAR_PX and np.array(out["camera_matrix"]).shape == (3, 3)
    assert cal.main(["images", str(tmp_path / "imgs"), "--runs", str(tmp_path / "runs")]) == 0
    assert len(list((tmp_path / "runs").iterdir())) == 2


def _fails(tmp_path, capsys, folder):
    code = cal.main(["images", str(folder), "--runs", str(tmp_path / "runs")])
    out = capsys.readouterr().out
    assert code == 1 and "FAIL" in out and "Traceback" not in out
    return out


def test_folder_missing_empty_or_without_images(tmp_path, capsys):
    _fails(tmp_path, capsys, tmp_path / "nope")
    (tmp_path / "empty").mkdir()
    _fails(tmp_path, capsys, tmp_path / "empty")


def test_folder_with_a_file_that_is_not_an_image(tmp_path, views, capsys):
    _save(tmp_path / "imgs", views)
    (tmp_path / "imgs" / "broken.png").write_text("not an image")
    assert "broken.png" in _fails(tmp_path, capsys, tmp_path / "imgs")


def test_folder_of_pictures_without_the_board(tmp_path, capsys):
    (tmp_path / "imgs").mkdir()
    rng = np.random.default_rng(0)
    for i in range(12):
        cv2.imwrite(str(tmp_path / "imgs" / f"n{i}.png"), rng.integers(0, 255, (480, 640), dtype=np.uint8))
    assert "views" in _fails(tmp_path, capsys, tmp_path / "imgs")


def test_folder_with_images_of_different_sizes(tmp_path, views, capsys):
    _save(tmp_path / "imgs", views)
    cv2.imwrite(str(tmp_path / "imgs" / "small.png"), cv2.resize(views[0][0], (320, 240)))
    assert "size" in _fails(tmp_path, capsys, tmp_path / "imgs")


def test_board_command_writes_a_printable_png(tmp_path, capsys):
    assert cal.main(["board", "--runs", str(tmp_path)]) == 0
    (folder,) = list(tmp_path.iterdir())
    img = cv2.imread(str(folder / "charuco_board.png"), cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.shape == cal.board_image().shape
    assert "square" in capsys.readouterr().out


def test_synthetic_command_passes(tmp_path, capsys):
    assert cal.main(["synthetic", "--runs", str(tmp_path)]) == 0
    assert "PASS" in capsys.readouterr().out


def test_folder_of_16_bit_images_is_refused_not_a_traceback(tmp_path, views, capsys):
    """Review finding: a 16-bit PNG reached OpenCV's detector and raised cv2.error."""
    (tmp_path / "imgs").mkdir()
    for i, (img, _pose) in enumerate(views):
        cv2.imwrite(str(tmp_path / "imgs" / f"v{i:02d}.png"), img.astype(np.uint16) * 257)
    assert "8-bit" in _fails(tmp_path, capsys, tmp_path / "imgs")


def test_four_channel_images_are_used_not_ignored(tmp_path, views, capsys):
    """Review finding: a BGRA image was silently read as 'no board'."""
    (tmp_path / "imgs").mkdir()
    for i, (img, _pose) in enumerate(views):
        cv2.imwrite(str(tmp_path / "imgs" / f"v{i:02d}.png"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA))
    assert cal.main(["images", str(tmp_path / "imgs"), "--runs", str(tmp_path / "runs")]) == 0
    assert "PASS" in capsys.readouterr().out


def _pdf_numbers(path):
    import re
    raw = path.read_bytes()
    media = [float(v) for v in re.search(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", raw).groups()]
    placed = re.search(rb"q ([\d.]+) 0 0 ([\d.]+) ([\d.]+) ([\d.]+) cm /Im0 Do Q", raw)
    image = re.search(rb"/Width (\d+) /Height (\d+)", raw)
    return raw, media, [float(v) for v in placed.groups()], [int(v) for v in image.groups()]


def test_board_pdf_has_squares_of_exactly_the_stated_size_on_an_a4_page(tmp_path):
    """The PNG has no physical size, so printing it 'at 100%' does not give 40 mm squares. The PDF states its size in points."""
    path = cal.write_board_pdf(tmp_path / "board.pdf")
    raw, media, (w_pt, h_pt, x_pt, y_pt), (px_w, px_h) = _pdf_numbers(path)
    assert raw.startswith(b"%PDF-1.4") and raw.rstrip().endswith(b"%%EOF")
    assert media == pytest.approx([841.89, 595.28])                          # A4 landscape in points
    mm = 25.4 / 72
    square_px = cal.PX_PER_SQUARE
    assert w_pt * mm / (px_w / square_px) == pytest.approx(cal.SQUARE_M * 1000, rel=1e-3)      # one square, in millimetres
    assert h_pt * mm / (px_h / square_px) == pytest.approx(cal.SQUARE_M * 1000, rel=1e-3)
    assert x_pt > 5 / mm and y_pt > 2 / mm                                   # the board starts at least 5 mm / 2 mm inside the page edge, more with the white margin
    assert (media[0] - x_pt - w_pt) == pytest.approx(x_pt, abs=0.01)         # centred


def test_board_pdf_image_is_the_board(tmp_path):
    import re
    import zlib
    raw = cal.write_board_pdf(tmp_path / "b.pdf").read_bytes()
    stream = raw[raw.index(b"stream\n", raw.index(b"/Subtype /Image")) + 7:]
    data = zlib.decompress(stream[:stream.index(b"\nendstream")])
    w, h = (int(v) for v in re.search(rb"/Width (\d+) /Height (\d+)", raw).groups())
    assert len(data) == w * h
    image = np.frombuffer(data, np.uint8).reshape(h, w)
    _, ids = cal.detect(image)
    assert len(ids) == (cal.SQUARES_X - 1) * (cal.SQUARES_Y - 1)             # every inner corner is found in the printed picture


def test_board_command_writes_the_png_and_the_pdf(tmp_path, capsys):
    assert cal.main(["board", "--runs", str(tmp_path)]) == 0
    (folder,) = list(tmp_path.iterdir())
    assert (folder / "charuco_board.png").exists() and (folder / "charuco_board_A4.pdf").exists()
    out = capsys.readouterr().out
    assert "Actual size" in out and "A4" in out


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="needs pdftoppm (poppler) to render the PDF independently")
def test_board_pdf_rendered_by_poppler_measures_280_by_200_mm(tmp_path):
    """An independent check of the printed size: a PDF renderer at 254 dpi (10 pixels per mm) must show the dark board 280 mm by 200 mm,
    inside the A4 landscape page (2970 by 2100 pixels)."""
    pdf = cal.write_board_pdf(tmp_path / "b.pdf")
    subprocess.run(["pdftoppm", "-r", "254", "-gray", "-png", "-singlefile", str(pdf), str(tmp_path / "page")], check=True)
    page = cv2.imread(str(tmp_path / "page.png"), cv2.IMREAD_GRAYSCALE)
    assert abs(page.shape[1] - 2970) <= 3 and abs(page.shape[0] - 2100) <= 3
    ys, xs = np.nonzero(page < 100)
    width_mm, height_mm = (xs.max() - xs.min() + 1) / 10, (ys.max() - ys.min() + 1) / 10
    assert width_mm == pytest.approx(cal.SQUARES_X * cal.SQUARE_M * 1000, abs=1.0)
    assert height_mm == pytest.approx(cal.SQUARES_Y * cal.SQUARE_M * 1000, abs=1.0)
    assert xs.min() / 10 >= 5 and ys.min() / 10 >= 5 and (page.shape[1] - xs.max()) / 10 >= 5 and (page.shape[0] - ys.max()) / 10 >= 5
