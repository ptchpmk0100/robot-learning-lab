"""J1: faults on a policy's commands, the kind of thing a safety filter has to stop. Each fault wraps any harness policy."""
from __future__ import annotations

import numpy as np

from rll.limits import N_ARM, Limits

FAULTS = ("noise", "spike", "gain")
_STREAM = 0xFA17                    # the faults' own random stream, apart from the conditions' and the environment's
NOISE_STD = 0.05                    # rad, on each of the six targets, every step
SPIKE_STEPS = 3                     # consecutive control steps on which the command is a random target
SPIKE_FIRST = (20, 200)             # the spike starts at a step drawn from this range (inclusive)
GAIN = 4.0                          # the arm's error from the measured joints is multiplied by this


class FaultedPolicy:
    """`fault` is one of FAULTS. Randomness depends on (seed, episode index), the index counting `reset` calls, so the
    same fault is replayed on the same episode whether or not a filter follows it."""

    def __init__(self, policy, fault: str, limits: Limits, seed: int = 0) -> None:
        if fault not in FAULTS:
            raise ValueError(f"unknown fault {fault!r}; the faults are {FAULTS}")
        self._policy, self._fault, self._limits, self._seed = policy, fault, limits, seed
        self._episode = -1
        self._rng = np.random.default_rng(0)
        self._t = 0
        self._spike_at = 0

    def reset(self) -> None:
        if hasattr(self._policy, "reset"):
            self._policy.reset()
        self._episode += 1
        self._rng = np.random.default_rng(np.random.SeedSequence([self._seed, _STREAM, self._episode]))
        self._t = 0
        self._spike_at = int(self._rng.integers(SPIKE_FIRST[0], SPIKE_FIRST[1] + 1))

    def __call__(self, obs):
        if self._episode < 0:
            self.reset()
        command = np.asarray(self._policy(obs), float).copy()
        t, self._t = self._t, self._t + 1
        if self._fault == "noise":
            command += self._rng.normal(0.0, NOISE_STD, size=command.shape)
        elif self._fault == "spike":
            if self._spike_at <= t < self._spike_at + SPIKE_STEPS:
                command = self._rng.uniform(np.array(self._limits.low), np.array(self._limits.high))
        elif self._fault == "gain":
            measured = np.asarray(obs["joint_pos"], float)
            command[:N_ARM] = measured[:N_ARM] + GAIN * (command[:N_ARM] - measured[:N_ARM])
        return command
