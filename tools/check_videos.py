"""Check rendered clip labels against simulator-state harness results.

The manifest is a JSON object with ``harness`` (a harness run folder, relative
to the manifest when not absolute) and a non-empty ``clips`` list.  Every clip
has ``file`` (relative to the manifest), ``policy``, ``task`` (lift or place),
``seed`` (development v2), and ``label`` (success or failure).
The harness outcome is independently reconstructed from its failed-seed list.
Checkpoint paths are compared from their ``runs/`` folder, so a committed manifest can name a policy without a home directory.

python tools/check_videos.py <manifest.json>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from rll.demo_curve import DEV_SEEDS, TASKS, Bad, read_harness, repo_policy, usable_text


def _manifest(path: Path) -> dict:
    if not path.is_file():
        raise Bad(f"manifest {path} is missing")
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as error:
        raise Bad(f"manifest {path} is not valid JSON ({type(error).__name__})") from None
    if not isinstance(value, dict):
        raise Bad("manifest must contain a JSON object")
    if not usable_text(value.get("harness")):
        raise Bad("manifest harness must be a non-empty printable path string")
    if not isinstance(value.get("clips"), list) or not value["clips"]:
        raise Bad("manifest clips must be a non-empty list")
    return value


def _duration(path: Path) -> float:
    try:
        done = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
        )
    except OSError as error:
        raise Bad(f"cannot run ffprobe for {path.name}: {type(error).__name__}") from None
    if done.returncode != 0:
        detail = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else f"exit {done.returncode}"
        raise Bad(f"ffprobe failed for {path.name}: {detail}")
    try:
        duration = float(done.stdout.strip())
    except ValueError:
        raise Bad(f"ffprobe returned malformed duration for {path.name}") from None
    if not math.isfinite(duration) or duration <= 0:
        raise Bad(f"{path.name} has zero duration")
    return duration


def _clip_path(base: Path, value: object, index: int) -> Path:
    if not usable_text(value):
        raise Bad(f"clip {index}: file must be a non-empty printable relative path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise Bad(f"clip {index}: file must stay under the manifest folder")
    return base / relative


def check(path: Path) -> int:
    manifest = _manifest(path)
    harness = Path(manifest["harness"])
    if not harness.is_absolute():
        harness = path.parent / harness
    _, cells = read_harness(harness)
    outcomes = {}
    ambiguous = set()
    for cell in cells:
        for seed in DEV_SEEDS:
            key = (repo_policy(cell["policy"]), cell["task"], seed)
            value = "failure" if seed in set(cell["failed_seeds"]) else "success"
            if key in outcomes and outcomes[key] != value:
                ambiguous.add(key)
            else:
                outcomes[key] = value
    seen = set()
    for index, clip in enumerate(manifest["clips"]):
        if not isinstance(clip, dict):
            raise Bad(f"clip {index} must be an object")
        policy, task, seed, label = (clip.get(field) for field in ("policy", "task", "seed", "label"))
        if not isinstance(policy, str) or not policy or task not in TASKS:
            raise Bad(f"clip {index}: policy and task are invalid")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed not in DEV_SEEDS:
            raise Bad(f"clip {index}: seed must be in development v2 40000-40099")
        if label not in ("success", "failure"):
            raise Bad(f"clip {index}: label must be success or failure")
        key = (repo_policy(policy), task, seed)
        if key in seen:
            raise Bad(f"clip {index}: policy/task/seed is repeated")
        seen.add(key)
        if key in ambiguous:
            raise Bad(f"clip {index}: harness has ambiguous outcomes for this policy/task/seed")
        if key not in outcomes:
            raise Bad(f"clip {index}: no harness result for this policy/task/seed")
        if label != outcomes[key]:
            raise Bad(f"clip {index}: label is {label}; harness result is {outcomes[key]}")
        clip_path = _clip_path(path.parent, clip.get("file"), index)
        if not os.path.isfile(clip_path):
            raise Bad(f"clip {index}: clip file is missing: {clip_path}")
        _duration(clip_path)
    return len(manifest["clips"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="check_videos.py")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    try:
        count = check(args.manifest)
    except Bad as error:
        print(f"FAIL: {error}")
        return 1
    print(f"PASS: {count} video label{'s' if count != 1 else ''} matches simulator state and every clip has positive duration")
    return 0


if __name__ == "__main__":
    sys.exit(main())
