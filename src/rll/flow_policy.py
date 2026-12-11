"""The flow policy as the gate runs it: fresh noise at each plan (P5 gate cycle 2).

`policy.onnx` starts every plan from one baked noise chunk, so it is a fixed function of the observation. The expert
demos wait above the cube longer than one chunk, which the observation cannot see through, and the baked chunk always
chose to keep waiting (`scripts/flow_noise_diagnosis.py`). Here the host sampler loops `velocity.onnx` from noise drawn
at each plan from a generator seeded by (the policy's noise seed, the episode seed), so a rerun repeats exactly."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rll import flow_sampler

NOISE_RULE = "fresh at each plan, generator seeded by (flow.noise_seed, episode seed)"


class FreshNoise:
    """`actions(observations) -> (B, H, 4)` for `PolicyV2`; call `start_episode(seed)` before each episode."""

    def __init__(self, folder, threads: int | None = 1) -> None:
        folder = Path(folder)
        run = json.loads((folder / "run.json").read_text())
        self._flow, self._chunk = run["flow"], run["chunk"]
        self._velocity = flow_sampler.OnnxVelocity(folder / "velocity.onnx", threads)
        self.start_episode(0)

    def start_episode(self, seed: int) -> None:
        self._rng = np.random.default_rng([self._flow["noise_seed"], seed])

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, np.float32)
        noise = self._rng.standard_normal((len(x), self._chunk, 4), dtype=np.float32)
        a = flow_sampler.sample(self._velocity, x, noise, self._flow["steps"])
        return flow_sampler.to_actions(a, self._flow["y_mean"], self._flow["y_std"], self._flow["closed_scale"])


def _score_part(args):
    folder, seeds, m, execute = args
    from teleop_il.env import Env
    from teleop_il.evaluation import evaluate
    from teleop_il.policy_v2 import PolicyV2
    actions, env = FreshNoise(folder), Env()
    policy = PolicyV2(actions, m=m, execute=execute)
    outcomes = []
    for seed in seeds:
        actions.start_episode(seed)
        outcomes.append(evaluate(policy, seeds=[seed], env=env).per_seed[0])
    return outcomes


def score(onnx, seeds, m, execute, workers=None) -> list[bool]:
    """The gate's scorer for a flow folder (same signature as `design_gate.default_scorer`; `onnx` names the folder)."""
    from multiprocessing import Pool
    folder, seeds = str(Path(onnx).parent), list(seeds)
    workers = workers or 1
    if workers == 1:
        return _score_part((folder, seeds, m, execute))
    parts = [seeds[i::workers] for i in range(workers)]
    with Pool(workers) as pool:
        results = pool.map(_score_part, [(folder, part, m, execute) for part in parts])
    outcome = {}
    for part, result in zip(parts, results):
        outcome.update(zip(part, result))
    return [outcome[seed] for seed in seeds]
