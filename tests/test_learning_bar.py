import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("learning_bar", ROOT / "tools/learning_bar.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(**ratios):
    task = lambda r: {"real": {"hold_ratio": r}}
    return {"results": {k: {"tasks": {"lift": task(a), "place": task(b)}} for k, (a, b) in ratios.items()}}


def test_bar_met_only_below_half_on_both_tasks():
    rows, message = load().judge(0, record(s40=(0.9, 0.8), s80=(0.4, 0.5), s120=(0.3, 0.45)), [40, 80, 120])
    assert [row["met"] for row in rows] == [False, False, True]
    assert message == "LEARNING BAR MET at samples [120]"


def test_no_met_checkpoint_reports_bar_not_met():
    _, message = load().judge(0, record(s40=(0.9, 0.8)), [40])
    assert message.startswith("LEARNING BAR NOT MET")


def test_failed_or_missing_frame_check_gives_no_verdict():
    module = load()
    good = record(s40=(0.1, 0.1))
    assert module.judge(1, good, [40])[1] == "FRAME CHECK FAILED, no verdict"
    assert module.judge(None, good, [40])[1] == "FRAME CHECK FAILED, no verdict"
    assert module.judge(0, None, [40])[1] == "FRAME CHECK FAILED, no verdict"


@pytest.mark.parametrize("bad", [
    {"results": {}},
    {"unrelated": 1},
    {"results": {"s40": {"tasks": {"lift": {"real": {"hold_ratio": True}}}}}},
    record(s40=(0.1, None)),
    record(s40=(0.1, float("nan"))),
    record(s40=(float("-inf"), 0.1)),
])
def test_a_result_without_every_ratio_gives_no_verdict(bad):
    """frame_check exits 0 when a task got no frames (no `real`) or the hold error is 0 (`hold_ratio` None)."""
    rows, message = load().judge(0, bad, [40])
    assert message == "FRAME CHECK FAILED, no verdict" and not rows[0]["met"]


def test_one_save_point_without_ratios_gives_no_verdict_for_the_run():
    _, message = load().judge(0, record(s40=(0.1, 0.1)), [40, 80])
    assert message == "FRAME CHECK FAILED, no verdict"


def test_no_save_point_gives_no_verdict():
    assert load().judge(0, record(s40=(0.1, 0.1)), [])[1] == "FRAME CHECK FAILED, no verdict"


def test_a_stricter_bar_can_be_asked_for_and_defaults_to_half():
    module = load()
    ratios = {"left": {"real": {"hold_ratio": 0.3}}, "middle": {"real": {"hold_ratio": 0.1}}}
    rec = {"results": {"s1": {"tasks": ratios}}}
    assert module.judge_tasks(rec, "s1", ("left", "middle"))[1] is True
    assert module.judge_tasks(rec, "s1", ("left", "middle"), bar=0.2)[1] is False
    assert module.judge_tasks(rec, "s1", ("middle",), bar=0.2)[1] is True
    assert module.judge_tasks(rec, "s1", ("left",), bar=0.3)[1] is False       # below, not at or below
