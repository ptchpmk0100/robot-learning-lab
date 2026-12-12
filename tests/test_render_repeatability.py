"""Check same-renderer and fresh-environment statistics on tiny images."""

import sys
from pathlib import Path

import numpy as np

from rll.seeds import SORT_DEMO_SEEDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import render_repeatability


def test_reports_changed_values_and_maximum_gap(monkeypatch, capsys):
    frames = iter([[[250, 1, 4]], [[249, 1, 4]], [[255, 0, 4]]])

    class RenderFixture:
        def reset(self, seed):
            assert seed == SORT_DEMO_SEEDS[0]

        def render(self):
            return np.array(next(frames), dtype=np.uint8)

    monkeypatch.setattr(render_repeatability, "Env", RenderFixture)
    monkeypatch.setattr(render_repeatability, "SEED", SORT_DEMO_SEEDS[0])
    monkeypatch.setattr(sys, "argv", ["render_repeatability.py", "--repeats", "1"])
    monkeypatch.setenv("MUJOCO_GL", "egl")

    assert render_repeatability.main() == 0
    assert capsys.readouterr().out.splitlines() == [
        "MUJOCO_GL=egl  same renderer: 1/1 renders differ from the first; most pixels differing 1, largest gap 1 gray level(s)",
        "MUJOCO_GL=egl  fresh environment: 1/1 renders differ from the first; most pixels differing 2, largest gap 5 gray level(s)",
    ]
