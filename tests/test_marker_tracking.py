"""P1 part A3: marker poses from images, and the Kalman filter on them. Synthetic sequences have a known truth; the folder runner
(the path real webcam frames take) has none, so it is checked by innovation consistency only."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from rll import calibration as cal
from rll import kalman
from rll import marker_tracking as mt

K = cal.synthetic_camera()


@pytest.fixture(scope="module")
def sequence():
    return mt.render_sequence(K, frames=120, seed=0, dropout=range(60, 70))


def test_pose_of_a_noise_free_view_is_accurate():
    (image, (rvec, tvec)), = cal.render_views(K, count=1, seed=5)
    pose = mt.board_pose(image, K, None)
    assert pose is not None
    centre = np.array([cal.SQUARES_X * cal.SQUARE_M / 2, cal.SQUARES_Y * cal.SQUARE_M / 2, 0.0])
    truth_centre = cv2.Rodrigues(rvec)[0] @ centre + tvec
    assert np.linalg.norm(pose.position - truth_centre) < 0.002
    angle = np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(pose.rvec)[0] @ cv2.Rodrigues(rvec)[0].T)[0]))
    assert angle < 1.0


def test_no_board_means_no_pose():
    assert mt.board_pose(np.full((480, 640), 128, np.uint8), K, None) is None


def test_sequence_is_seeded_and_has_the_dropout(sequence):
    again = mt.render_sequence(K, frames=120, seed=0, dropout=range(60, 70))
    np.testing.assert_array_equal(sequence.images[0], again.images[0])
    assert sequence.truth.shape == (120, 3)
    assert all(mt.board_pose(sequence.images[i], K, None) is None for i in range(60, 70))
    assert mt.board_pose(sequence.images[50], K, None) is not None


def _measure(sequence):
    out = []
    for image in sequence.images:
        pose = mt.board_pose(image, K, None)
        out.append(None if pose is None else pose.position)
    return mt.add_position_noise(out, mt.POSITION_NOISE_M, 1)


def _run(sequence):
    measured = _measure(sequence)
    run = mt.track(measured, mt.DT, mt.estimate_sigma(measured[:20]), mt.PROCESS_Q)
    seen = np.array([m is not None for m in measured])
    raw = np.array([np.linalg.norm(m - t) for m, t in zip(measured, sequence.truth, strict=True) if m is not None])
    return run, seen, raw, np.linalg.norm(run.estimate - sequence.truth, axis=1)


def test_filter_beats_the_raw_measurements(sequence):
    _, seen, raw, filt = _run(sequence)
    assert np.sqrt(np.mean(filt[seen] ** 2)) < np.sqrt(np.mean(raw ** 2))


@pytest.mark.xfail(strict=True, reason="known failure, recorded not loosened: with 3 mm position noise the velocity estimate is noisy and "
                                       "coasting for 0.5 s drifts to about 6 cm against the 10 mm bar (README, P1 part A3); strict, so a fix shows up")
def test_dropout_is_coasted_within_the_budget_under_position_noise(sequence):
    _, _, _, filt = _run(sequence)
    assert filt[60:70].max() < mt.DROPOUT_BUDGET_M


def test_dropout_is_coasted_within_the_budget_without_position_noise(sequence):
    """The same bar with the images' own noise only (positions good to under a millimetre) passes: the failure above is the noise."""
    measured = [None if (p := mt.board_pose(im, K, None)) is None else p.position for im in sequence.images]
    run = mt.track(measured, mt.DT, mt.estimate_sigma(measured[:20]), mt.PROCESS_Q)
    assert np.linalg.norm(run.estimate - sequence.truth, axis=1)[60:70].max() < mt.DROPOUT_BUDGET_M


def test_innovations_are_not_overconfident(sequence):
    run, *_ = _run(sequence)
    _, upper = kalman.chi2_bounds(3, run.nis.size)
    assert run.nis.mean() < upper, (run.nis.mean(), upper)


def test_an_overconfident_filter_is_caught(sequence):
    """Negative control: measurement noise 10x too small in sigma (100x in R) AND process noise 100x too small makes the filter trust
    itself; the innovation statistic must go over its bound."""
    measured = _measure(sequence)
    run = mt.track(measured, mt.DT, mt.estimate_sigma(measured[:20]) / 10, mt.PROCESS_Q / 100)
    _, upper = kalman.chi2_bounds(3, run.nis.size)
    assert run.nis.mean() > upper


def test_measurement_noise_alone_too_small_is_not_caught_known_limit(sequence):
    """A measured limit of the check, recorded: with the process noise at 1.0 m^2/s^3 the innovation covariance is dominated by the process
    noise, so R alone 100x too small does NOT push the mean NIS over its bound (the plan expected it would). The check catches an
    overconfident filter, not a wrong R on its own. If this test starts failing the limit has gone."""
    measured = _measure(sequence)
    run = mt.track(measured, mt.DT, mt.estimate_sigma(measured[:20]) / 10, mt.PROCESS_Q)
    _, upper = kalman.chi2_bounds(3, run.nis.size)
    assert run.nis.mean() < upper


def _write_clip(folder, sequence, count=60):
    folder.mkdir(exist_ok=True)
    for i, image in enumerate(sequence.images[:count]):
        cv2.imwrite(str(folder / f"f{i:03d}.png"), image)


def _calibration_file(path):
    path.write_text(json.dumps({"camera_matrix": K.tolist(), "distortion": [0, 0, 0, 0, 0], "rms_px": 0.1, "image_size": [640, 480]}))
    return path


def test_clip_runner_passes_and_writes_a_new_folder(tmp_path, sequence, capsys):
    _write_clip(tmp_path / "clip", sequence)
    calib = _calibration_file(tmp_path / "calibration.json")
    args = ["clip", str(tmp_path / "clip"), "--calibration", str(calib), "--static", "15", "--runs", str(tmp_path / "runs")]
    assert mt.main(args) == 0
    assert "PASS" in capsys.readouterr().out
    (folder,) = list((tmp_path / "runs").iterdir())
    res = json.loads((folder / "results.json").read_text())
    assert res["frames"] == 60 and res["frames_with_pose"] == 60 and res["truth"].startswith("none")
    assert mt.main(args) == 0 and len(list((tmp_path / "runs").iterdir())) == 2


@pytest.mark.parametrize("case", ["missing_folder", "empty_folder", "bad_image", "no_calibration", "calibration_not_json",
                                  "calibration_null", "calibration_bad_matrix", "no_board_anywhere", "too_few_static",
                                  "sixteen_bit", "wrong_image_size", "no_image_size", "zero_focal_length"])
def test_clip_runner_fails_loudly_on_bad_input(tmp_path, sequence, capsys, case):
    clip, calib = tmp_path / "clip", _calibration_file(tmp_path / "calibration.json")
    static = "15"
    if case == "missing_folder":
        clip = tmp_path / "nope"
    elif case == "empty_folder":
        clip.mkdir()
    elif case == "bad_image":
        _write_clip(clip, sequence, 20)
        (clip / "zz.png").write_text("not an image")
    elif case == "no_calibration":
        _write_clip(clip, sequence, 20)
        calib = tmp_path / "absent.json"
    elif case == "calibration_not_json":
        _write_clip(clip, sequence, 20)
        calib.write_text("{oops")
    elif case == "calibration_null":
        _write_clip(clip, sequence, 20)
        calib.write_text("null")
    elif case == "calibration_bad_matrix":
        _write_clip(clip, sequence, 20)
        calib.write_text(json.dumps({"camera_matrix": [[1, 2], [3, 4]], "distortion": [0, 0, 0, 0, 0]}))
    elif case == "no_board_anywhere":
        clip.mkdir()
        for i in range(20):
            cv2.imwrite(str(clip / f"n{i}.png"), np.full((480, 640), 120, np.uint8))
    elif case == "sixteen_bit":
        clip.mkdir()
        for i, image in enumerate(sequence.images[:20]):
            cv2.imwrite(str(clip / f"f{i:03d}.png"), image.astype(np.uint16) * 257)
    elif case == "wrong_image_size":
        _write_clip(clip, sequence, 20)
        calib.write_text(json.dumps({"camera_matrix": K.tolist(), "distortion": [0] * 5, "image_size": [1280, 720]}))
    elif case == "no_image_size":
        _write_clip(clip, sequence, 20)
        calib.write_text(json.dumps({"camera_matrix": K.tolist(), "distortion": [0] * 5}))
    elif case == "zero_focal_length":
        _write_clip(clip, sequence, 20)
        calib.write_text(json.dumps({"camera_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 1]], "distortion": [0] * 5, "image_size": [640, 480]}))
    elif case == "too_few_static":
        _write_clip(clip, sequence, 20)
        static = "2"
    code = mt.main(["clip", str(clip), "--calibration", str(calib), "--static", static, "--runs", str(tmp_path / "runs")])
    out = capsys.readouterr().out
    assert code == 1 and "FAIL" in out and "Traceback" not in out


def test_synthetic_command_reports_the_known_dropout_failure(tmp_path, capsys):
    """The command's verdict today is FAIL on the dropout clause only; the other two clauses pass. A fix flips this test."""
    assert mt.main(["synthetic", "--runs", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "dropout" in out and "not better than the raw" not in out and "over their upper bound" not in out
    assert len(list(tmp_path.iterdir())) == 1


def test_position_noise_has_the_stated_sigma():
    flat = [np.zeros(3)] * 4000 + [None]
    noisy = mt.add_position_noise(flat, 0.003, 0)
    assert noisy[-1] is None
    assert np.array(noisy[:-1]).std() == pytest.approx(0.003, rel=0.05)
