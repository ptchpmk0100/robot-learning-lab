"""A new folder under runs/ for each stage (never overwritten, never reused)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path


def new_run_folder(runs_dir: Path, suffix: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runs_dir.mkdir(parents=True, exist_ok=True)
    for n in range(1, 1000):
        folder = runs_dir / (f"{stamp}-{suffix}" if n == 1 else f"{stamp}-{n}-{suffix}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise RuntimeError("could not make a new run folder")
