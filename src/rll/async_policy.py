"""Asynchronous execution (D3, P5-04): a chunk policy whose inference takes `delay_steps` control steps, with at most one
inference in flight, in simulated time (one step is 50 ms; the delay is whole steps, as `rll.delayed_policy`).

A chunk requested from the observation of step t_r is anchored at the gripper position seen at t_r; move i of it is the
move planned for step t_r + i. Modes:

- `sync` (sync-blocking): the arm waits for each answer, holding its last command (the start pose before the first
  chunk); the chunk lands d steps after the request and is played from move 0 for `horizon` steps; then the next request
  is made. What a robot does when it stops to think.
- `naive` (naive async): a request every `horizon` steps while the arm keeps moving; the answer lands d steps later and
  replaces the old chunk at once, played from move t - t_r (the moves for the steps already gone are skipped). Needs
  d < horizon (one request in flight) and horizon + d <= CHUNK (the old chunk lasts until the new one lands).
- `ensemble` (async with temporal ensembling): the same request schedule as `naive`; every chunk that has landed and is
  still live is blended with ACT's weights exp(-m i), i = 0 the oldest (`PolicyV2`'s blend).
- `rtc` (real-time chunking, `rll.rtc`): the `naive` schedule, but each new chunk is sampled by guided inpainting toward
  the chunk playing at the request. `chunk_fn` must have `guided(x, previous, d, s)`, where `previous` is the playing
  chunk's moves for the steps the new chunk covers, re-expressed from the gripper position seen at the new request, with
  their closed logits unchanged ((H - s, 4)). The first request, with nothing playing, samples plainly.

Until the first chunk lands the arm holds the pose it started in. At d = 0, `naive` and `sync` give exactly the commands
of `PolicyV2(execute=horizon)`, and `ensemble` with horizon 1 gives those of `PolicyV2(execute="ensemble")` (tested)."""
from __future__ import annotations

import numpy as np
from teleop_il.policy_v2 import CHUNK, CLOSE_ABOVE, ENSEMBLE_M, OPEN_BELOW, PolicyV2

MODES = ("sync", "naive", "ensemble")          # any chunk policy
ALL_MODES = (*MODES, "rtc")                   # rtc needs a flow policy (a guided sampler)
BETA = 5.0            # rtc's default guidance limit: the paper's value (arXiv 2506.07339); P5-07 may choose another


def check_settings(delay_steps, horizon, mode, modes=ALL_MODES) -> None:
    """Refuse settings that are impossible for `mode`, before any episode runs."""
    if mode not in modes:
        raise ValueError(f"mode must be one of {modes}, not {mode!r}")
    if delay_steps < 0 or delay_steps != int(delay_steps):
        raise ValueError(f"delay_steps must be a whole number of control steps, not {delay_steps}")
    if horizon != int(horizon) or not 1 <= horizon <= CHUNK:
        raise ValueError(f"the horizon is 1 to {CHUNK} steps, not {horizon}")
    if mode != "sync":
        if delay_steps >= horizon:
            raise ValueError(f"a delay of {delay_steps} steps needs a horizon above it ({horizon}): one request in flight")
        if horizon + delay_steps > CHUNK:
            raise ValueError(f"horizon {horizon} + delay {delay_steps} outlasts a {CHUNK}-step chunk")


class AsyncPolicy(PolicyV2):
    def __init__(self, chunk_fn, delay_steps: int, horizon: int, mode: str, m: float = ENSEMBLE_M, controller=None,
                 observe=None) -> None:
        check_settings(delay_steps, horizon, mode)
        if mode == "rtc" and not callable(getattr(chunk_fn, "guided", None)):
            raise ValueError("mode rtc needs a chunk function with a guided sampler (`guided(x, previous, d, s)`)")
        self._delay, self._horizon, self._mode = int(delay_steps), int(horizon), mode
        super().__init__(chunk_fn, m=m, execute=int(horizon), controller=controller, observe=observe)

    def reset(self) -> None:
        super().reset()
        self._pending = None          # (arrival step, request step, absolute targets, closed probabilities)
        self._last_request = None
        self._last_command = None
        self._raw = None              # (request step, gripper position, raw chunk) of the newest request, for rtc

    def _request_due(self, t: int) -> bool:
        if self._pending is not None:
            return False
        if self._last_request is None:
            return True
        if self._mode == "sync":      # the chunk that landed has played `horizon` moves
            return t - (self._last_request + self._delay) >= self._horizon
        return t - self._last_request >= self._horizon

    def __call__(self, obs) -> np.ndarray:
        joints = np.asarray(obs["joint_pos"], float)
        ee = self._controller.gripper_position(joints)
        t = self._t
        if self._last_command is None:
            self._last_command = joints.copy()
        if self._request_due(t):
            x = self._observe(obs, joints, ee)
            if self._mode == "rtc" and self._raw is not None:
                start, ee_old, raw = self._raw
                tail = raw[t - start:].copy()
                tail[:, :3] += ee_old - ee                       # the old moves, from where the gripper is now
                out = np.asarray(self._actions.guided(*x, tail, self._delay, self._horizon)[0], float)
            else:
                out = np.asarray(self._actions(*x)[0], float)
            self._raw = (t, ee, out)
            self._pending = (t + self._delay, t, ee + out[:, :3], 1.0 / (1.0 + np.exp(-out[:, 3])))
            self._last_request = t
        if self._pending is not None and self._pending[0] <= t:
            _, start, targets, probs = self._pending
            # sync-blocking plays the chunk from move 0 when it lands: its start is the landing step
            self._chunks.append((t if self._mode == "sync" else start, targets, probs))
            self._pending = None
        self._t += 1
        if not self._chunks or (self._mode == "sync" and self._pending is not None):
            return self._last_command.copy()      # waiting: the start pose, or the last command while sync blocks
        horizon = len(self._chunks[-1][1])
        self._chunks = [c for c in self._chunks if t - c[0] < horizon]
        if self._mode == "ensemble":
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
        self._last_command = np.asarray(self._controller.command(joints, target, self._closed))
        return self._last_command.copy()
