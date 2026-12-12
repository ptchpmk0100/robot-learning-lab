"""The SmolVLA learning bar (docs/BARS.md bar 6) judged from a frame_check result.

A save point meets the bar when its frame-check error over holding still is below 0.5 on both lift and place
(on each tray for a sorting run; below 0.2 for the sorting memorize run).
A frame check that exited non-zero, left no result, or lacks a finite ratio for any save point and task gives
no verdict at all: a missing number is not a "bar not met" (frame_check itself exits 0 when a task got no frames). Used by Cell 5 of notebooks/s1_a6_kaggle_smolvla.ipynb.
"""

from __future__ import annotations

import math

BAR = 0.5
TASKS = ("lift", "place")
NO_VERDICT = "FRAME CHECK FAILED, no verdict"


def judge_tasks(record: dict, name: str, tasks: tuple[str, ...], bar: float = BAR) -> tuple[dict, bool | None]:
    """Bar 6 on each task (or sorting tray) of one checkpoint: the ratios, and met, or None when any ratio is missing.
    `bar` is 0.5 unless a stricter mark is asked for (the memorize test uses 0.2); met means every ratio is below it."""
    results = record.get("results")
    entry = results.get(name) if isinstance(results, dict) else None
    rows = entry.get("tasks") if isinstance(entry, dict) else None
    ratios = {}
    for task in tasks:
        row = rows.get(task) if isinstance(rows, dict) else None
        real = row.get("real") if isinstance(row, dict) else None
        ratio = real.get("hold_ratio") if isinstance(real, dict) else None
        number = isinstance(ratio, (int, float)) and not isinstance(ratio, bool)
        ratios[task] = ratio if number and math.isfinite(ratio) else None
    if not ratios or None in ratios.values():
        return ratios, None
    return ratios, all(ratio < bar for ratio in ratios.values())


def judge(
    frame_exit: int | None, record: dict | None, samples: list[int], tasks: tuple[str, ...] = TASKS, bar: float = BAR
) -> tuple[list[dict], str]:
    """Rows (samples, one ratio per task or tray, met) for each save point and the verdict line to print."""
    record = record if isinstance(record, dict) else {}
    rows = []
    for count in samples:
        ratios, met = judge_tasks(record, f"s{count}", tasks, bar)
        rows.append({"samples": count, **ratios, "met": bool(met)})
    if frame_exit != 0 or not rows or any(row[task] is None for row in rows for task in tasks):
        return rows, NO_VERDICT
    met = [row["samples"] for row in rows if row["met"]]
    if met:
        return rows, f"LEARNING BAR MET at samples {met}"
    return rows, "LEARNING BAR NOT MET at any save point: no checkpoint is scored as final"
