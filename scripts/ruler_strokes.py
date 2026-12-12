"""Every stroke of a ruler session, between consecutive presses of one marker pair: how far the arm and the hand travelled
and whether the target sat on a workspace limit. A diagnostic for a session that `rll.teleop_quality` refuses to scale (not a
gate): it shows whether the strokes were the same length and whether the arm could follow.

    env -u PYTHONPATH uv run python scripts/ruler_strokes.py runs/f1-session/ruler-3.npz
"""
import itertools
import sys
from zipfile import BadZipFile

import numpy as np
from teleop_il.teleop import TeleopConfig

from rll.teleop_quality import AXIS_KEYS, load_log, marker_frames

_SETTLE = 5          # the pose at a press is the mean of its last frames, as in rll.teleop_quality


def _pose(log, frame):
    window = slice(max(frame - _SETTLE + 1, 0), frame + 1)
    image = log["filtered"][window, :2]
    image = image[~np.isnan(image).any(axis=1)]
    return log["ee"][window].mean(axis=0), image.mean(axis=0) if len(image) else np.full(2, np.nan)


def _stroke_lines(log):
    lines = []
    cfg = TeleopConfig()
    low, high = np.array(cfg.low), np.array(cfg.high)
    for axis, (k1, k2) in AXIS_KEYS.items():
        column, unit = (1, "width") if axis == "left_right" else (2, "height")
        marks = sorted([(int(i), k1) for i in marker_frames(log, k1)] + [(int(i), k2) for i in marker_frames(log, k2)])
        lines.append(f"{axis} presses: {''.join(k for _, k in marks)}")
        for (a, _), (b, _) in itertools.pairwise(marks):
            (ee_a, img_a), (ee_b, img_b) = _pose(log, a), _pose(log, b)
            hand = abs((img_b - img_a)[0 if axis == "left_right" else 1])
            move = log["target"][a:b + 1]
            clipped = bool(np.any(move <= low + 1e-9) or np.any(move >= high - 1e-9))
            lines.append(f"  {a:5d}->{b:5d}  arm {abs(ee_b[column] - ee_a[column]) * 100:5.1f} cm  "
                         f"hand {hand:.2f} of image {unit}  clipped={clipped}")
    return lines


def main(path: str) -> int | None:
    try:
        log = load_log(path)
        if any(len(log[name]) != len(log["key"]) for name in ("ee", "filtered", "target")):
            raise ValueError("key, ee, filtered, and target must share the same frame count")
        lines = _stroke_lines(log)
    except (OSError, EOFError, BadZipFile, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        print(f"FAIL: cannot read the ruler session: {error!r}")
        return 1
    print("\n".join(lines))
    return None


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
