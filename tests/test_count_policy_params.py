import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package

from scripts import count_policy_params as cp


def test_image_shape_parses_and_bad_shapes_are_refused():
    assert cp.parse_image("3x224x224") == (3, 224, 224)
    assert cp.parse_image("3X240x320") == (3, 240, 320)
    for bad in ("224", "3x224", "3x0x224", "ax1x1", "3x-1x2", ""):
        with pytest.raises(ValueError):
            cp.parse_image(bad)


def test_result_and_fail_lines_are_one_line_each():
    assert cp.result_line("act", 5, 4) == "RESULT act total=5 trainable_default=4"
    line = cp.fail_line("pi0", OSError("a\nb\n" + "x" * 500))
    assert "\n" not in line and line.startswith("FAIL pi0 OSError: a b") and len(line) < 340


@pytest.mark.parametrize("argv", [[], ["act", "--image", "bad"], ["act", "--state", "0"], ["act", "--action-dim", "-1"]])
def test_bad_arguments_are_one_fail_line_before_lerobot_is_imported(argv, capsys):
    assert cp.main(argv) == 1
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("FAIL:")
    assert "lerobot" not in sys.modules
