"""`python -m rll.exec_scores --policy DIR --scene standard --scene push`: each policy run by the asynchronous executor
(`rll.async_policy`: sync-blocking, naive async, async with temporal ensembling) with the inference taking 0 to 300 ms
(simulated time, whole 50 ms control steps), on each scene, over development v2 seeds, with the null checks of each scene.

Bar P5-b is in the exit code: on every scene, naive async at 0 ms must give exactly the commands of `PolicyV2(execute=s)`
(the same horizon s) at every step of every seed, and the same outcome per seed. Exit 0 only if that holds and the null
checks pass; a low score at a long delay is a measurement, not a failure. A malformed policy folder prints FAIL and exits
1 before any scoring. Writes a new folder under runs/ (one file per policy and scene under cells/ as each ends)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from teleop_il.evaluation import evaluate

from rll.async_policy import ALL_MODES, BETA, MODES, AsyncPolicy, check_settings
from rll.condition_env import ConditionEnv
from rll.delayed_policy import LEVELS_MS, delay_steps
from rll.gate import null_problems
from rll.policy_scores import CONDITIONS
from rll.run_folder import new_run_folder
from rll.seeds import DEV_V2

SCENES = {c.name: c for c in CONDITIONS}
HORIZON = 10          # assumed until P5-07 chooses it on P5_TUNE_SEEDS: d up to 6 steps fits (d < s, s + d <= 20)


class PolicyFolderError(ValueError):
    pass


def _load_flow(folder: Path, run: dict, beta: float):
    """A flow policy folder (`rll.flow_design`) as `FlowChunks`: the torch velocity of policy.pt looped by the host
    sampler from noise.npy, so every mode, rtc included, uses the same sampler (and rtc gets its VJP by autograd)."""
    import pickle

    import torch

    from rll.flow_design import FlowNet
    from rll.rtc import FlowChunks, TorchVelocity
    flow = run.get("flow")
    if not isinstance(flow, dict) or not all(k in flow for k in ("steps", "y_mean", "y_std", "closed_scale")):
        raise PolicyFolderError(f"{folder}: run.json of a flow design lacks flow.steps, y_mean, y_std or closed_scale")
    try:
        state = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
        obs_size, d_model = state["x_mean"].numel(), state["state_in.weight"].shape[0]
        net = FlowNet(np.zeros(obs_size), np.ones(obs_size), np.zeros(3), np.ones(3), state["noise"].shape[1],
                      d_model=d_model)
        net.load_state_dict(state)
        noise = np.load(folder / "noise.npy")
    except (OSError, RuntimeError, KeyError, ValueError, TypeError, AttributeError, pickle.UnpicklingError) as e:
        raise PolicyFolderError(f"{folder}: policy.pt or noise.npy does not load ({type(e).__name__})") from None
    if not np.array_equal(noise, net.noise.numpy()[0]):           # two records of the same noise must agree
        raise PolicyFolderError(f"{folder}: noise.npy differs from the noise inside policy.pt")
    return FlowChunks(TorchVelocity(net), noise, int(flow["steps"]), flow["y_mean"], flow["y_std"],
                      float(flow["closed_scale"]), beta=beta)


def load_chunk_fn(folder, beta: float = BETA):
    """(chunk function, ensemble weight m) of a trained state-policy folder; PolicyFolderError if it is malformed.
    A flow folder (run.json design "flow") loads as `FlowChunks` with guidance limit `beta`; any other as policy.onnx."""
    folder = Path(folder)
    try:
        run = json.loads((folder / "run.json").read_text())
    except (OSError, ValueError) as e:
        raise PolicyFolderError(f"{folder}: run.json unreadable ({e})") from None
    m = run.get("m") if isinstance(run, dict) else None
    if isinstance(m, bool) or not isinstance(m, (int, float)) or not math.isfinite(m):
        raise PolicyFolderError(f"{folder}: run.json has no numeric ensemble weight m")
    if run.get("design") == "flow":
        return _load_flow(folder, run, beta), float(m)
    from onnxruntime.capi.onnxruntime_pybind11_state import (
        Fail,
        InvalidGraph,
        InvalidProtobuf,
        NoSuchFile,
    )
    from teleop_il.policy_v2 import OnnxPolicyV2
    try:
        return OnnxPolicyV2(str(folder / "policy.onnx")).actions, float(m)
    except (OSError, Fail, InvalidGraph, InvalidProtobuf, NoSuchFile) as e:   # ONNX Runtime's own types, not OSError
        raise PolicyFolderError(f"{folder}: policy.onnx does not load ({type(e).__name__})") from None


def sync_policy(chunk_fn, m, s):
    from teleop_il.policy_v2 import PolicyV2
    return PolicyV2(chunk_fn, m=m, execute=s)


class Recorder:
    """Records every command of every episode of the wrapped policy."""

    def __init__(self, policy) -> None:
        self.policy, self.episodes = policy, []

    def reset(self) -> None:
        self.policy.reset()
        self.episodes.append([])

    def __call__(self, obs):
        command = self.policy(obs)
        self.episodes[-1].append(np.array(command, float))
        return command


def first_difference(a: Recorder, b: Recorder, seeds) -> list | None:
    """[seed, step] of the first command that differs (or of a length mismatch); None if all are equal."""
    for seed, ea, eb in zip(seeds, a.episodes, b.episodes, strict=True):
        for step in range(max(len(ea), len(eb))):
            if step >= len(ea) or step >= len(eb) or not np.array_equal(ea[step], eb[step]):
                return [int(seed), step]
    return None


def _row(result) -> dict:
    return {"n": result.n, "successes": result.successes, "ci": [result.ci_low, result.ci_high],
            "per_seed": list(result.per_seed)}


def _table(policies: list[dict]) -> str:
    rows = [("policy", "scene", "mode", "delay ms", "lifts", "95% CI")]
    for p in policies:
        for sc in p["scenes"]:
            ref = sc["sync_reference"]
            rows.append((p["path"], sc["scene"], f"PolicyV2(execute={sc['horizon']})", "0",
                         f"{ref['successes']}/{ref['n']}", f"{ref['ci'][0]:.2f}-{ref['ci'][1]:.2f}"))
            rows += [(p["path"], sc["scene"], r["mode"], str(r["delay_ms"]), f"{r['successes']}/{r['n']}",
                      f"{r['ci'][0]:.2f}-{r['ci'][1]:.2f}") for r in sc["rows"]]
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows)


def main(argv=None, *, seeds=DEV_V2, levels_ms=LEVELS_MS, chunk_loader=load_chunk_fn, sync_factory=sync_policy,
         modes_available=ALL_MODES, default_modes=MODES, policy_factory=None) -> int:
    parser = argparse.ArgumentParser(prog="rll.exec_scores", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    parser.add_argument("--policy", action="append", required=True, help="a policy folder (repeatable)")
    parser.add_argument("--scene", action="append", required=True, choices=sorted(SCENES), help="repeatable")
    parser.add_argument("--mode", action="append", choices=modes_available,
                        help=f"repeatable; default {default_modes}; rtc needs a flow policy")
    parser.add_argument("--beta", type=float, default=BETA, help=f"rtc guidance limit (default {BETA}, the paper's)")
    parser.add_argument("--horizon", type=int, default=HORIZON, help=f"steps played per request (default {HORIZON})")
    parser.add_argument("--delay-ms", type=int, action="append", help="a delay level (repeatable; default 0 to 300 by 50)")
    args = parser.parse_args(argv)
    started = time.time()
    modes = tuple(args.mode or default_modes)
    if args.delay_ms:
        levels_ms = tuple(args.delay_ms)
    try:                                                      # impossible settings: FAIL before any run
        if not levels_ms or levels_ms[0] != 0:
            raise ValueError("the levels must start at 0 ms: that row is checked against PolicyV2 (bar P5-b)")
        steps_of = [delay_steps(ms) for ms in levels_ms]       # refuses a value between control steps
        for mode in modes:
            for d in steps_of:
                check_settings(d, args.horizon, mode, modes_available)
    except ValueError as e:
        print(f"FAIL: {e}")
        return 1
    make = policy_factory or (lambda chunk_fn, d, s, mode, m: AsyncPolicy(chunk_fn, d, s, mode, m=m))

    loaded = {}
    for path in args.policy:
        try:
            loaded[path] = chunk_loader(path, args.beta)
        except PolicyFolderError as e:
            print(f"FAIL: malformed policy folder: {e}")
            return 1
        if "rtc" in modes and not callable(getattr(loaded[path][0], "guided", None)):
            print(f"FAIL: {path}: mode rtc needs a flow policy (a guided sampler)")
            return 1

    folder = new_run_folder(Path(args.runs_dir), "exec-scores")
    (folder / "cells").mkdir()
    problems_of = {name: null_problems(ConditionEnv(SCENES[name]), seeds) for name in args.scene}
    ok, policies = not any(problems_of.values()), []
    for i, path in enumerate(args.policy):
        chunk_fn, m = loaded[path]
        scenes = []
        for name in args.scene:
            scene = SCENES[name]
            reference = Recorder(sync_factory(chunk_fn, m, args.horizon))
            ref_result = evaluate(reference, seeds=seeds, env=ConditionEnv(scene))
            rows, difference, outcomes_equal = [], None, None
            for mode in modes:
                for ms, d in zip(levels_ms, steps_of):
                    policy = make(chunk_fn, d, args.horizon, mode, m)
                    recorder = Recorder(policy) if (mode == "naive" and d == 0) else None
                    result = evaluate(recorder or policy, seeds=seeds, env=ConditionEnv(scene))
                    rows.append({"mode": mode, "delay_ms": ms, "delay_steps": d, **_row(result)})
                    if recorder is not None:
                        difference = first_difference(recorder, reference, seeds)
                        outcomes_equal = list(result.per_seed) == list(ref_result.per_seed)
            if outcomes_equal is None:     # naive not among the rows: the P5-b check still runs, as its own episodes
                check = Recorder(make(chunk_fn, 0, args.horizon, "naive", m))
                check_result = evaluate(check, seeds=seeds, env=ConditionEnv(scene))
                difference = first_difference(check, reference, seeds)
                outcomes_equal = list(check_result.per_seed) == list(ref_result.per_seed)
            equal = difference is None and outcomes_equal
            cell = {"scene": name, "horizon": args.horizon, "null_problems": problems_of[name],
                    "sync_reference": _row(ref_result), "async_equals_sync": equal, "first_difference": difference,
                    "outcomes_equal": outcomes_equal, "rows": rows}
            (folder / "cells" / f"{i}-{name}.json").write_text(json.dumps({"path": path, **cell}, indent=2) + "\n")
            ok = ok and equal
            scenes.append(cell)
        policies.append({"path": path, "m": m, "scenes": scenes})

    table = _table(policies)
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.exec_scores",
                     *(argv if argv is not None else sys.argv[1:])],
         "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "levels_ms": list(levels_ms), "modes": list(modes),
         "horizon": args.horizon, "beta": args.beta if "rtc" in modes else None, "seconds": time.time() - started, "policies": policies, "passed": ok},
        indent=2) + "\n")
    print(table)
    print(f"{'PASS' if ok else 'FAIL'}: {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
