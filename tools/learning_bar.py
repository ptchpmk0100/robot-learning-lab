"""The SmolVLA learning bar (docs/BARS.md bar 6) judged from a frame_check result.

A save point meets the bar when its frame-check error over holding still is below 0.5 on both lift and place.
A frame check that exited non-zero, left no result, or lacks a finite ratio for any save point and task gives
no verdict at all: a missing number is not a "bar not met" (frame_check itself exits 0 when a task got no frames). Used by Cell 5 of notebooks/s1_a6_kaggle_smolvla.ipynb.
"""

from __future__ import annotations

import math

BAR = 0.5
TASKS = ("lift", "place")
NO_VERDICT = "FRAME CHECK FAILED, no verdict"


def _ratio(record: dict, samples: int, task: str) -> float | None:
    results = record.get("results")
    entry = results.get(f"s{samples}") if isinstance(results, dict) else None
    tasks = entry.get("tasks") if isinstance(entry, dict) else None
    task_row = tasks.get(task) if isinstance(tasks, dict) else None
    real = task_row.get("real") if isinstance(task_row, dict) else None
    ratio = real.get("hold_ratio") if isinstance(real, dict) else None
    number = isinstance(ratio, (int, float)) and not isinstance(ratio, bool)
    return ratio if number and math.isfinite(ratio) else None


def judge(frame_exit: int | None, record: dict | None, samples: list[int]) -> tuple[list[dict], str]:
    """Rows (samples, lift, place, met) for each save point and the verdict line to print."""
    record = record if isinstance(record, dict) else {}
    rows = []
    for count in samples:
        lift, place = (_ratio(record, count, task) for task in TASKS)
        met = lift is not None and place is not None and lift < BAR and place < BAR
        rows.append({"samples": count, "lift": lift, "place": place, "met": met})
    if frame_exit != 0 or not rows or any(row[task] is None for row in rows for task in TASKS):
        return rows, NO_VERDICT
    met = [row["samples"] for row in rows if row["met"]]
    if met:
        return rows, f"LEARNING BAR MET at samples {met}"
    return rows, "LEARNING BAR NOT MET at any save point: no checkpoint is scored as final"
