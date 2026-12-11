"""`python -m rll.design_gate --design {mlp,act,flow} --data EXPERT_DEMOS --seed N`: the expert-clone gate. Trains the design
on the 80 training demos of the scripted-expert data, scores it on the development seeds 20000-20099 with the foundation's
harness, runs the null checks, and compares the exported ONNX with PyTorch on recorded observations. Exit 0 only if it
lifts at least 90 of 100 (exactly 100 seeds, trained on exactly 80 demos), the null checks pass and ONNX agrees within 1e-4; a new folder under runs/ either way.
The flow design is scored with fresh noise at each plan (`rll.flow_policy`) and its host sampler must agree with
`policy.onnx` too; `--policy DIR` scores an already trained flow folder, after checking it, instead of training."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from rll import designs, train_design
from rll.run_folder import new_run_folder

REQUIRED = 90                 # of 100 development seeds (ticket 20, design gate of the foundation)
ONNX_TOLERANCE = 1e-4
TRAIN_EPISODES = 80           # the gate is defined on 80 demos; fewer or more is not this gate


def default_scorer(onnx, seeds, m, execute, workers=None):
    from teleop_il.train_v2 import score
    return score(onnx, list(seeds), m, execute, workers=workers or max(1, min(10, (os.cpu_count() or 2) - 1)))


def default_null_checks():
    from teleop_il.evaluation import null_checks
    return null_checks()


def onnx_max_abs_diff(folder, model, data, episodes: int = 5) -> float:
    """Largest difference between the exported graph and PyTorch on the validation demos' observations."""
    from teleop_il import policy_v2 as pv
    from teleop_il.dataset import read_dataset, split
    ds = read_dataset(data)
    _, val_files = split(ds.manifest["episodes"], val_fraction=0.2, seed=0)
    by_file = dict(zip((e["file"] for e in ds.manifest["episodes"]), ds.episodes))
    x = np.vstack([pv.episode_features(by_file[f]) for f in val_files[:episodes]])
    return float(np.abs(pv.OnnxPolicyV2(Path(folder) / "policy.onnx").actions(x) - pv.torch_actions(model, x)).max())


def load_trained(folder: Path, args):
    """An existing flow folder as (folder, model, run), each field checked against the files or the dataset."""
    import torch
    from teleop_il import policy_v2 as pv
    from teleop_il.dataset import MANIFEST

    from rll import flow_parity
    from rll.flow_design import FlowNet
    flow_parity.compare(folder, args.data)                 # the files, their hashes, the noise and the flow fields
    run = json.loads((folder / "run.json").read_text())

    def expect(name, value):
        if run.get(name) != value or type(run.get(name)) is not type(value):
            raise flow_parity.Malformed(f"run.json {name} is {run.get(name)!r}, expected {value!r}")

    expect("design", "flow")
    expect("seed", args.seed)
    expect("execute", "ensemble")
    expect("m", pv.ENSEMBLE_M)
    expect("data_manifest_sha256", hashlib.sha256((Path(args.data) / MANIFEST).read_bytes()).hexdigest())
    episodes = run.get("train_episodes")
    if type(episodes) is not int or episodes < 1:
        raise flow_parity.Malformed(f"run.json train_episodes is {episodes!r}")
    x, _, found = train_design.training_arrays(args.data, episodes)
    expect("train_episodes", found)
    expect("rows", len(x))
    try:
        state = torch.load(folder / "policy.pt", weights_only=True)
        model = FlowNet(state["x_mean"], state["x_std"], state["y_mean"], state["y_std"], run["chunk"],
                        d_model=state["state_in.weight"].shape[0])
        model.load_state_dict(state)
    except Exception as err:  # noqa: BLE001  any unreadable weights file is a FAIL line, not a traceback
        raise flow_parity.Malformed(f"policy.pt cannot be loaded ({type(err).__name__})") from None
    expect("parameters", int(sum(p.numel() for p in model.parameters())))
    if type(run.get("seconds")) is not float:
        raise flow_parity.Malformed("run.json seconds is not a number")
    return folder, model.eval(), run


def main(argv=None, *, scorer=default_scorer, null_checks=default_null_checks) -> int:
    ap = argparse.ArgumentParser(prog="rll.design_gate", description=__doc__)
    ap.add_argument("--design", required=True, choices=designs.NAMES)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=None, help="scoring processes (default: up to 10); 1 on a shared machine")
    ap.add_argument("--policy", default=None, help="score this already trained flow folder instead of training")
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args(argv)
    from teleop_il.evaluation import DEV_SEEDS, wilson_interval
    started = time.time()

    trained = None
    if args.policy:
        from rll import flow_parity
        try:
            if args.design != "flow":
                raise flow_parity.Malformed("--policy rescoring is for the flow design only")
            trained = load_trained(Path(args.policy).resolve(), args)
        except (flow_parity.Malformed, OSError) as err:
            print(f"FAIL: {err}")
            return 1
    folder = new_run_folder(Path(args.runs_dir), "design-gate")
    if trained:
        policy, model, run = trained
    else:
        train_argv = ["--design", args.design, "--data", args.data, "--seed", str(args.seed), "--epochs", str(args.epochs),
                      "--batch-size", str(args.batch_size), "--lr", str(args.lr), "--runs-dir", str(folder)]
        if args.width:
            train_argv += ["--width", str(args.width)]
        policy, model, run = train_design.train_folder(train_design.parser().parse_args(train_argv), train_argv)
    extra, sampler_ok = {}, True
    if args.design == "flow":
        from rll import flow_parity, flow_policy
        if scorer is default_scorer:
            scorer = flow_policy.score
        sampler_diff = flow_parity.compare(policy, args.data)["max_abs_diff"]
        sampler_ok = sampler_diff <= ONNX_TOLERANCE
        extra = {"noise": flow_policy.NOISE_RULE, "sampler_max_abs_diff": sampler_diff}

    seeds = list(DEV_SEEDS)
    outcomes = scorer(str(policy / "policy.onnx"), seeds, run["m"], run["execute"],
                      **({"workers": args.workers} if args.workers else {}))
    k, n = int(sum(outcomes)), len(outcomes)
    low, high = wilson_interval(k, n)
    problems = null_checks()
    diff = onnx_max_abs_diff(policy, model, args.data)
    passed = (n == len(DEV_SEEDS) and k * 100 >= REQUIRED * n and run["train_episodes"] == TRAIN_EPISODES
              and not problems and diff <= ONNX_TOLERANCE and sampler_ok)
    result = {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.design_gate",
                          *(argv if argv is not None else sys.argv[1:])],
              "design": args.design, "seed": args.seed, "data": args.data, "trained_here": trained is None, **extra,
              "policy_folder": str(policy) if trained else policy.name,
              "train_episodes": run["train_episodes"], "required_train_episodes": TRAIN_EPISODES, "parameters": run["parameters"], "seeds": [seeds[0], seeds[-1]],
              "n": n, "successes": k, "ci": [low, high], "per_seed": [bool(o) for o in outcomes],
              "required": REQUIRED, "null_problems": problems, "onnx_max_abs_diff": diff,
              "onnx_tolerance": ONNX_TOLERANCE, "workers": args.workers, "training_seconds": run["seconds"],
              "seconds": time.time() - started, "passed": passed}
    table = (f"{args.design} seed {args.seed}: {k}/{n} lifts (95% CI {low:.2f}-{high:.2f}), required {REQUIRED}; "
             f"null checks {'pass' if not problems else 'FAIL: ' + '; '.join(problems)}; "
             f"ONNX max difference {diff:.2e} (tolerance {ONNX_TOLERANCE:.0e})")
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(table)
    print(f"{'PASS' if passed else 'FAIL'}: {folder}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
