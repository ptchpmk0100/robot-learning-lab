"""Injected inference latency (D2): the state policy of `teleop_il.policy_v2` with every chunk arriving late.

A chunk requested from the observation of step t arrives at step t + k (k whole control steps; one step is 50 ms of
simulated time) and is played from index k, the move planned for the step it is used in, anchored at the gripper position
the network saw at the request. Until the first chunk arrives the arm holds the pose it started in. Requests follow the
plain policy's schedule (every step for the ensemble, every k_exec steps for an integer `execute`), so the network is not
slowed down: latency is the only thing that changes. At delay 0 the commands equal `PolicyV2`'s exactly (tested).

This is not the stress suite's `delay` condition, which makes the *observed cube pose* old; here the observation is
fresh and the *answer* is old."""
from __future__ import annotations

import numpy as np
from teleop_il.env import CONTROL_DT
from teleop_il.policy_v2 import CHUNK, CLOSE_ABOVE, OPEN_BELOW, PolicyV2

STEP_MS = round(CONTROL_DT * 1000)                 # 50 ms of simulated time per control step
LEVELS_MS = tuple(range(0, 301, STEP_MS))          # the path-D range: 0 to 300 ms


def delay_steps(ms) -> int:
    """A delay in milliseconds as whole control steps; a value between steps is refused rather than rounded."""
    steps = ms / STEP_MS
    if ms < 0 or steps != int(steps):
        raise ValueError(f"a delay is a whole number of {STEP_MS} ms control steps, not {ms} ms")
    return int(steps)


class DelayedPolicyV2(PolicyV2):
    def __init__(self, actions_fn, delay_steps: int = 0, **kwargs) -> None:
        if delay_steps < 0 or delay_steps != int(delay_steps):
            raise ValueError(f"delay_steps must be a whole number of control steps, not {delay_steps}")
        if delay_steps >= CHUNK:
            raise ValueError(f"a delay of {delay_steps} steps outlasts a {CHUNK}-step chunk: nothing would ever play")
        execute = kwargs.get("execute", "ensemble")
        if execute != "ensemble" and not 1 <= execute <= CHUNK:
            raise ValueError(f"execute must be 'ensemble' or a re-plan interval of 1 to {CHUNK} steps, not {execute}")
        self._delay = int(delay_steps)
        super().__init__(actions_fn, **kwargs)

    def reset(self) -> None:
        super().reset()
        self._pending = []                # (arrival step, request step, absolute targets, closed probabilities)
        self._last_request = None
        self._hold = None

    def __call__(self, obs) -> np.ndarray:
        joints = np.asarray(obs["joint_pos"], float)
        ee = self._controller.gripper_position(joints)
        t = self._t
        if self._hold is None:
            self._hold = joints.copy()
        if self._execute == "ensemble":
            request = True
        else:           # re-plan every `execute` steps (the same schedule as the plain policy)
            request = self._last_request is None or t - self._last_request >= int(self._execute)
        if request:
            out = np.asarray(self._actions(*self._observe(obs, joints, ee))[0], float)
            self._pending.append((t + self._delay, t, ee + out[:, :3], 1.0 / (1.0 + np.exp(-out[:, 3]))))
            self._last_request = t
        self._chunks += [(start, targets, probs) for arrival, start, targets, probs in self._pending if arrival <= t]
        self._pending = [p for p in self._pending if p[0] > t]
        self._t += 1
        if not self._chunks:                # the first chunk is still on its way
            return self._hold.copy()
        horizon = len(self._chunks[-1][1])
        self._chunks = [c for c in self._chunks if t - c[0] < horizon]
        if self._execute == "ensemble":
            w = np.exp(-self._m * np.arange(len(self._chunks)))          # i = 0 is the oldest chunk
            target = sum(wi * c[1][t - c[0]] for wi, c in zip(w, self._chunks)) / w.sum()
            p = float(sum(wi * c[2][t - c[0]] for wi, c in zip(w, self._chunks)) / w.sum())
        else:
            start, targets, probs = self._chunks[-1]
            target, p = targets[t - start], float(probs[t - start])
        if self._closed and p < OPEN_BELOW:
            self._closed = False
        elif not self._closed and p > CLOSE_ABOVE:
            self._closed = True
        return self._controller.command(joints, target, self._closed)
