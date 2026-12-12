"""Encode a small sorting clip with simulator state controlling the captions."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

from rll.seeds import SORT_TUNE_SEEDS
from rll.sort_scene import CUBE_HALF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import sort_video


class CubeInTray(sort_video.SortEnv):
    def reset(self, seed, tray=None):
        obs = super().reset(seed, tray=tray)
        target = sort_video.TRAYS[tray]
        self.place_cube((*target.center_xy, target.floor_top + CUBE_HALF))
        return obs


def test_encodes_front_and_wrist_clip_from_a_short_episode(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", "1")
    monkeypatch.setenv("LP_NUM_THREADS", "2")
    monkeypatch.setattr(sort_video, "SortEnv", CubeInTray)
    monkeypatch.setattr(sort_video, "SortExpert", lambda: Mock(side_effect=lambda obs: obs["joint_pos"]))
    monkeypatch.setattr(sort_video, "SORT_DEV_SEEDS", SORT_TUNE_SEEDS[:1])
    monkeypatch.setattr(sort_video, "EPISODE_STEPS", 24)
    monkeypatch.setattr(sort_video, "_AFTER_SUCCESS", 1)
    monkeypatch.setattr(sort_video, "TRAYS", {"left": sort_video.TRAYS["left"]})
    monkeypatch.setattr(sort_video, "HEIGHT", 64)
    monkeypatch.setattr(sort_video, "WIDTH", 96)
    monkeypatch.setattr(sort_video, "FPS", 2)

    assert sort_video.main() == 0
    (folder,) = (tmp_path / "runs").iterdir()
    assert folder.name.endswith("-sort-video")
    clip = folder / "sort.mp4"
    assert capsys.readouterr().out.splitlines() == ["left: success", str(clip.relative_to(tmp_path))]
    info = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height",
         "-of", "csv=p=0", str(clip)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert info.stdout.strip() == "h264,192,64"
