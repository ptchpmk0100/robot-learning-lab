"""P1 part B helper: the tool that saves webcam photos and a clip for the calibration and marker commands. Tested with a fake camera;
the real webcam and the preview window are not touched by tests."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from rll import calibration as cal
from rll import webcam


class FakeCamera:
    def __init__(self, frames, opened=True, size=(640, 480)):
        self.frames, self.opened, self.size, self.released, self.set_calls = list(frames), opened, size, False, []

    def isOpened(self):
        return self.opened

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def set(self, prop, value):
        self.set_calls.append((prop, value))
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: self.size[0], cv2.CAP_PROP_FRAME_HEIGHT: self.size[1]}.get(prop, 0)

    def release(self):
        self.released = True


def _frame(value=100, size=(640, 480)):
    return np.full((size[1], size[0], 3), value, np.uint8)


class Clock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_clip_saves_numbered_frames_at_the_asked_rate(tmp_path):
    cam, clock = FakeCamera([_frame(i % 256) for i in range(400)]), Clock()
    folder = webcam.record_clip(cam, tmp_path, seconds=2.0, fps=20, countdown_s=0, now=clock.now, sleep=clock.sleep)
    names = sorted(p.name for p in folder.glob("*.png"))
    assert names[0] == "f000.png" and len(names) == 40 and names[-1] == "f039.png"
    assert cam.released
    assert cv2.imread(str(folder / "f000.png")).shape == (480, 640, 3)


def test_clip_goes_into_a_new_folder_each_time(tmp_path):
    clock = Clock()
    a = webcam.record_clip(FakeCamera([_frame()] * 300), tmp_path, 1.0, 20, 0, clock.now, clock.sleep)
    b = webcam.record_clip(FakeCamera([_frame()] * 300), tmp_path, 1.0, 20, 0, clock.now, clock.sleep)
    assert a != b and a.exists() and b.exists()


def test_camera_that_does_not_open_is_a_clear_failure(tmp_path):
    cam = FakeCamera([], opened=False)
    with pytest.raises(webcam.WebcamError, match="open"):
        webcam.open_camera(lambda index: cam, 0)
    assert cam.released


def test_camera_that_returns_no_frames_stops_with_an_error(tmp_path):
    clock = Clock()
    with pytest.raises(webcam.WebcamError, match="frame"):
        webcam.record_clip(FakeCamera([_frame()] * 3), tmp_path, 5.0, 20, 0, clock.now, clock.sleep)


def test_camera_is_asked_for_640_by_480_and_a_wrong_size_is_refused():
    cam = FakeCamera([], size=(640, 480))
    webcam.open_camera(lambda index: cam, 0)
    assert (cv2.CAP_PROP_FRAME_WIDTH, 640) in cam.set_calls and (cv2.CAP_PROP_FRAME_HEIGHT, 480) in cam.set_calls
    with pytest.raises(webcam.WebcamError, match="640x480"):
        webcam.open_camera(lambda index: FakeCamera([], size=(1280, 720)), 0)


def test_photo_is_saved_only_when_the_board_is_seen(tmp_path):
    board = cal.render_views(cal.synthetic_camera(), 1, 0)[0][0]
    folder = webcam.new_photo_folder(tmp_path)
    saved = webcam.save_photo(folder, cv2.cvtColor(board, cv2.COLOR_GRAY2BGR), 0)
    assert saved is not None and saved.exists()
    assert webcam.save_photo(folder, _frame(), 1) is None
    assert [p.name for p in folder.glob("*.png")] == ["p000.png"]


def test_board_status_text_says_how_many_corners():
    board = cal.render_views(cal.synthetic_camera(), 1, 0)[0][0]
    assert "corners" in webcam.board_status(cv2.cvtColor(board, cv2.COLOR_GRAY2BGR))
    assert "not seen" in webcam.board_status(_frame())


def test_command_line_reports_a_missing_camera(tmp_path, capsys):
    code = webcam.main(["clip", "--camera", "99", "--runs", str(tmp_path), "--seconds", "1"])
    out = capsys.readouterr().out
    assert code == 1 and "FAIL" in out and "Traceback" not in out
