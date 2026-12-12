"""Render both preview views into a fresh temporary run folder."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from rll.seeds import SORT_DEMO_SEEDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import sort_scene_preview


def test_writes_front_and_top_panels(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", "1")
    monkeypatch.setattr(sort_scene_preview, "SIZE", (64, 128))
    monkeypatch.setattr(sort_scene_preview, "SORT_DEV_SEEDS", SORT_DEMO_SEEDS[:1])

    assert sort_scene_preview.main([]) == 0
    (folder,) = (tmp_path / "runs").iterdir()
    assert folder.name.endswith("-sort-preview")
    preview = folder / "preview.png"
    assert capsys.readouterr().out.strip() == str(preview.relative_to(tmp_path))
    with Image.open(preview) as image:
        assert image.mode == "RGB"
        assert image.size == (256, 64)
        pixels = np.asarray(image)
        front, top = pixels[23:, :128], pixels[23:, 128:]
        assert front.std() > 0
        assert top.std() > 0
        assert not np.array_equal(front, top)
