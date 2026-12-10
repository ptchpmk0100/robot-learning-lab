"""`python -m rll.flow_parity --policy DIR`: the host sampler (`rll.flow_sampler`) looping velocity.onnx from noise.npy
equals the unrolled policy.onnx of the same flow-policy folder within 1e-4, on recorded observations (the first
`--episodes` validation demos of the data the policy was trained on, or of `--data`).

Before comparing it checks the folder against independent sources: each file's sha256 against run.json (`flow` block),
and noise.npy against a fresh draw from the generator seed run.json declares. Exit 0 only if every check holds; a missing
or malformed folder, file or field prints FAIL and exits 1, never a traceback. Writes a new folder under runs/ when the
comparison runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from rll.run_folder import new_run_folder

TOLERANCE = 1e-4
ACTION_SIZE = 4


class Malformed(Exception):
    pass


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _flow_block(folder: Path) -> tuple[dict, dict]:
    if not folder.is_dir():
        raise Malformed(f"{folder} is not a folder")
    for name in ("run.json", "policy.onnx", "velocity.onnx", "noise.npy"):
        if not (folder / name).is_file():
            raise Malformed(f"{folder / name} is missing")
    try:
        run = json.loads((folder / "run.json").read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as err:
        raise Malformed(f"run.json is not JSON ({err})") from None
    if not isinstance(run, dict) or not isinstance(run.get("flow"), dict):
        raise Malformed("run.json has no `flow` block (not a flow-policy folder)")
    flow = run["flow"]
    for key in ("steps", "noise_seed"):
        if type(flow.get(key)) is not int or flow[key] < 0:
            raise Malformed(f"run.json flow.{key} is not a whole number: {flow.get(key)!r}")
    if flow["steps"] < 1:
        raise Malformed("run.json flow.steps is below 1")
    if type(run.get("chunk")) is not int or run["chunk"] < 1:
        raise Malformed(f"run.json chunk is not a whole number: {run.get('chunk')!r}")
    if not isinstance(flow.get("closed_scale"), (int, float)) or isinstance(flow.get("closed_scale"), bool):
        raise Malformed(f"run.json flow.closed_scale is not a number: {flow.get('closed_scale')!r}")
    for key in ("y_mean", "y_std"):
        value = flow.get(key)
        if (not isinstance(value, list) or len(value) != 3
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)):
            raise Malformed(f"run.json flow.{key} is not a list of 3 numbers: {value!r}")
    for key in ("policy_onnx_sha256", "velocity_onnx_sha256", "noise_sha256"):
        if not isinstance(flow.get(key), str):
            raise Malformed(f"run.json flow.{key} is missing")
    return run, flow


def _check_files(folder: Path, run: dict, flow: dict) -> np.ndarray:
    for name, key in (("policy.onnx", "policy_onnx_sha256"), ("velocity.onnx", "velocity_onnx_sha256"),
                      ("noise.npy", "noise_sha256")):
        if sha256(folder / name) != flow[key]:
            raise Malformed(f"{name} does not match its sha256 in run.json")
    try:
        noise = np.load(folder / "noise.npy", allow_pickle=False)
    except (ValueError, OSError) as err:
        raise Malformed(f"noise.npy cannot be read ({err})") from None
    if noise.shape != (run["chunk"], ACTION_SIZE) or noise.dtype != np.float32:
        raise Malformed(f"noise.npy has shape {noise.shape} {noise.dtype}, expected ({run['chunk']}, {ACTION_SIZE}) float32")
    import torch
    declared = torch.randn(1, run["chunk"], ACTION_SIZE, generator=torch.Generator().manual_seed(flow["noise_seed"]))
    if not np.array_equal(noise, declared.numpy()[0]):
        raise Malformed(f"noise.npy is not the draw of generator seed {flow['noise_seed']} that run.json declares")
    return noise


def recorded_observations(data, episodes: int) -> np.ndarray:
    from teleop_il import policy_v2 as pv
    from teleop_il.dataset import read_dataset, split
    try:
        ds = read_dataset(data)
        _, val_files = split(ds.manifest["episodes"], val_fraction=0.2, seed=0)
        by_file = dict(zip((e["file"] for e in ds.manifest["episodes"]), ds.episodes))
        return np.vstack([pv.episode_features(by_file[f]) for f in val_files[:episodes]]).astype(np.float32)
    except Exception as err:  # noqa: BLE001  any unreadable dataset is a FAIL line, not a traceback
        raise Malformed(f"cannot read observations from {data} ({type(err).__name__}: {err})") from None


def compare(folder: Path, data=None, episodes: int = 5) -> dict:
    from teleop_il import policy_v2 as pv

    from rll import flow_sampler
    run, flow = _flow_block(folder)
    noise = _check_files(folder, run, flow)
    x = recorded_observations(data or run.get("data"), episodes)
    try:
        policy = pv.OnnxPolicyV2(folder / "policy.onnx").actions(x)
        velocity = flow_sampler.OnnxVelocity(folder / "velocity.onnx")
        host = flow_sampler.to_actions(
            flow_sampler.sample(velocity, x, np.broadcast_to(noise, (len(x), *noise.shape)), flow["steps"]),
            flow["y_mean"], flow["y_std"], flow["closed_scale"])
    except Exception as err:  # noqa: BLE001  an unloadable or wrongly shaped graph
        raise Malformed(f"cannot run the graphs ({type(err).__name__}: {err})") from None
    if host.shape != policy.shape:
        raise Malformed(f"host sampler gives {host.shape}, policy.onnx gives {policy.shape}")
    return {"rows": len(x), "steps": flow["steps"], "noise_seed": flow["noise_seed"],
            "max_abs_diff": float(np.abs(host - policy).max())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rll.flow_parity", description=__doc__)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--data", default=None, help="dataset of the recorded observations; default: the policy's training data")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args(argv)
    folder = Path(args.policy)
    try:
        found = compare(folder, args.data, args.episodes)
    except Malformed as err:
        print(f"FAIL: {err}")
        return 1
    passed = found["max_abs_diff"] <= TOLERANCE
    out = new_run_folder(Path(args.runs_dir), "flow-parity")
    result = {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.flow_parity",
                          *(argv if argv is not None else sys.argv[1:])],
              "policy": str(folder), **found, "tolerance": TOLERANCE, "passed": passed}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    line = (f"host sampler over velocity.onnx vs policy.onnx: max difference {found['max_abs_diff']:.2e} on {found['rows']} "
            f"recorded observations, {found['steps']} steps (tolerance {TOLERANCE:.0e})")
    print(f"{'PASS' if passed else 'FAIL'}: {line}; {out}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
