"""S1/A1 check: `python tools/spike_summary.py runs/<stamp>-colab-spike`.

Reads the folder the Colab notebook wrote (env.json, dataset_load.json, one JSON per policy) and prints
`policy, peak_vram_gb, step_s, exit` per policy. Exit 0 only if every file is present, well formed and complete.
Anything missing or malformed prints FAIL and exits 1; there is never a traceback.

Rules for a policy row:
- `policy` must equal the file name (the file name is the independent source for it).
- exit 0: `peak_vram_gb` and `step_s` are real positive numbers (not null, not a string, not a boolean, not NaN/inf).
- exit not 0: the run failed. That is a finding, not a broken file: `failure` must hold the reason as text, and the row
  is printed as FAILED. A failed row with no reason fails the check.
The dataset numbers and channel-first image shape are compared with the known export (100 episodes, 16075 frames,
3x96x128: README N1 and the export's info.json), not with the file itself.
The environment and measurement fields have no second source (they are readings from the Colab machine), so they are
checked for presence and type only.

I set the architecture and acceptance checks; assistants help suggest code for repetitive tasks only; I reviewed and ran it."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

POLICIES = ("act", "smolvla_full", "smolvla_lora", "diffusion_smoke")
EXPECTED_EPISODES = 100   # README N1: 100 lift demos
EXPECTED_FRAMES = 16075   # README N1: 16075 frames
EXPECTED_IMAGE_SHAPE = [3, 96, 128]  # export info.json is HWC; LeRobot samples are CHW
ENV_TEXT = ("python", "torch", "lerobot", "gpu_name")


class Bad(Exception):
    pass


def read_object(path: Path) -> dict:
    if not path.is_file():
        raise Bad(f"{path.name} is missing")
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError, UnicodeDecodeError) as error:
        raise Bad(f"{path.name} is not valid JSON ({type(error).__name__})") from None
    if not isinstance(data, dict):
        raise Bad(f"{path.name} must hold a JSON object, not {type(data).__name__}")
    return data


def real_positive(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_env(run: Path) -> dict:
    env = read_object(run / "env.json")
    for field in ENV_TEXT:
        if not isinstance(env.get(field), str) or not env[field].strip():
            raise Bad(f"env.json: {field} must be a non-empty string")
    if not real_positive(env.get("gpu_total_gb")):
        raise Bad("env.json: gpu_total_gb must be a positive number (no GPU was seen)")
    return env


def check_dataset(run: Path) -> dict:
    data = read_object(run / "dataset_load.json")
    for field, expected in (("n_episodes", EXPECTED_EPISODES), ("n_frames", EXPECTED_FRAMES)):
        value = data.get(field)
        if not is_int(value) or value != expected:
            raise Bad(f"dataset_load.json: {field} is {value!r}, the export has {expected}")
    shape = data.get("image_shape")
    if shape != EXPECTED_IMAGE_SHAPE:
        raise Bad(f"dataset_load.json: image_shape is {shape!r}, the export produces {EXPECTED_IMAGE_SHAPE}")
    return data


def check_row(run: Path, policy: str) -> dict:
    name = f"{policy}.json"
    row = read_object(run / name)
    for field in ("policy", "peak_vram_gb", "step_s", "exit"):
        if field not in row:
            raise Bad(f"{name}: field {field} is missing")
    if row["policy"] != policy:
        raise Bad(f"{name}: policy is {row['policy']!r}, the file is {policy!r}")
    if not is_int(row["exit"]):
        raise Bad(f"{name}: exit must be an integer, not {row['exit']!r}")
    if row["exit"] == 0:
        for field in ("peak_vram_gb", "step_s"):
            if not real_positive(row[field]):
                raise Bad(f"{name}: {field} is {row[field]!r}; a run that exited 0 needs a positive number")
    else:
        failure = row.get("failure")
        if not isinstance(failure, str) or not failure.strip():
            raise Bad(f"{name}: exit is {row['exit']} but there is no `failure` text saying why")
    return row


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("FAIL: usage: python tools/spike_summary.py runs/<stamp>-colab-spike")
        return 1
    run = Path(argv[0])
    try:
        if not run.is_dir():
            raise Bad(f"{run} is not a folder")
        env = check_env(run)
        data = check_dataset(run)
        rows = [check_row(run, policy) for policy in POLICIES]
    except Bad as problem:
        print(f"FAIL: {problem}")
        return 1
    print(f"environment: python {env['python']}, torch {env['torch']}, lerobot {env['lerobot']}, "
          f"{env['gpu_name']} {env['gpu_total_gb']} GB")
    print(f"dataset: {data['n_episodes']} episodes, {data['n_frames']} frames, image {data['image_shape']}")
    print(f"{'policy':<18}{'peak_vram_gb':>14}{'step_s':>10}{'exit':>6}")
    failed = 0
    for row in rows:
        if row["exit"] == 0:
            print(f"{row['policy']:<18}{row['peak_vram_gb']:>14.2f}{row['step_s']:>10.3f}{row['exit']:>6}")
        else:
            failed += 1
            print(f"{row['policy']:<18}{'FAILED':>14}{'':>10}{row['exit']:>6}   {row['failure'][:300]}")
    print(f"PASS: all fields present; {len(rows) - failed} of {len(rows)} runs finished, {failed} failed with a reason")
    return 0


if __name__ == "__main__":
    sys.exit(main())
