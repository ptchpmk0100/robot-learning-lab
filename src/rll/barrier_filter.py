"""J4: a discrete-time barrier-function filter on the gripper position.

For each face i of the workspace box, h_i(q) is the signed distance of the gripper from that face (positive inside):
p - low and high - p, six values. The filter changes a joint command as little as possible (least squares in joint
space) so that every face keeps h_i(t+1) >= (1 - gamma) h_i(t). gamma in (0, 1]: gamma = 1 lets the gripper go up to
the face in one step, a small gamma lets it close only that fraction of its distance per step; outside the box
(h_i < 0) the same inequality pulls it back in by that fraction.

The constraint is linearised through the gripper Jacobian (given, or by central differences), solved as a small
quadratic programme by enumerating active faces (at most 2**6 sets), and relinearised at the result a few times
(sequential QP). If the kinematics are so nonlinear that this still leaves a violation and the gripper is inside the
box, the step is shortened by bisection (holding still always satisfies the inequality inside the box).

gamma is chosen later on `rll.seeds.BARRIER_TUNE_SEEDS` only.
"""
from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np

FEASIBLE = 1e-10            # slack allowed on a linearised constraint when picking the QP's answer
TOLERANCE = 1e-9            # metres a true h(t+1) may fall short of (1 - gamma) h(t) before the step is shortened
BISECTION_STEPS = 30


def _vector(name: str, value, size: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or (size is not None and array.shape[0] != size) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 1-D vector" + (f" of length {size}" if size else "") + f", got {value!r}")
    return array


class BarrierFilter:
    """`filter(q, command)` returns the joint command closest to `command` whose gripper keeps the barrier inequality.

    forward(q) -> gripper position (3,); jacobian(q) -> (3, len(q)), central differences when omitted."""

    def __init__(self, forward: Callable, low, high, gamma: float,
                 jacobian: Callable | None = None, iterations: int = 5, step: float = 1e-6) -> None:
        self.low, self.high = _vector("low", low, 3), _vector("high", high, 3)
        if not np.all(self.low < self.high):
            raise ValueError(f"box low {low} must be below high {high} on every axis")
        gamma = float(gamma)
        if not 0.0 < gamma <= 1.0:                       # also rejects NaN
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        self.gamma = gamma
        self._forward, self._jacobian = forward, jacobian
        self.iterations, self.step = int(iterations), float(step)

    def h(self, q) -> np.ndarray:
        """Signed distance to the six faces: x, y, z low faces, then x, y, z high faces."""
        p = np.asarray(self._forward(q), dtype=float)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError(f"forward kinematics must return a finite 3-vector, got {p!r}")
        return np.concatenate([p - self.low, self.high - p])

    def _grad(self, q: np.ndarray) -> np.ndarray:
        if self._jacobian is not None:
            jac = np.asarray(self._jacobian(q), dtype=float)
            if jac.shape != (3, q.size):
                raise ValueError(f"jacobian must be (3, {q.size}), got {jac.shape}")
        else:
            jac = np.empty((3, q.size))
            for j in range(q.size):
                e = np.zeros(q.size)
                e[j] = self.step
                jac[:, j] = (self.h(q + e)[:3] - self.h(q - e)[:3]) / (2 * self.step)
        return np.vstack([jac, -jac])

    @staticmethod
    def _project(u: np.ndarray, G: np.ndarray, b: np.ndarray) -> np.ndarray:
        """argmin ||d - u|| subject to G d >= b. The optimum is the projection of u onto some active set's affine
        subspace; every feasible projection is at least as far, so the nearest feasible one is the optimum."""
        if np.all(G @ u >= b - FEASIBLE):
            return u
        best, best_cost, least_bad, least_violation = None, np.inf, u, np.inf
        for size in range(1, len(b) + 1):
            for active in itertools.combinations(range(len(b)), size):
                A, r = G[list(active)], b[list(active)]
                d = u + np.linalg.pinv(A) @ (r - A @ u)
                violation = float(np.max(b - G @ d))
                if violation <= FEASIBLE:
                    cost = float(np.sum((d - u) ** 2))
                    if cost < best_cost:
                        best, best_cost = d, cost
                elif violation < least_violation:
                    least_bad, least_violation = d, violation
        return best if best is not None else least_bad

    def _short(self, q: np.ndarray, d: np.ndarray, bound: np.ndarray) -> float:
        return float(np.max(bound - self.h(q + d)))

    def __call__(self, q, command) -> np.ndarray:
        q = _vector("q", q)
        command = _vector("command", command, q.size)
        h_now = self.h(q)
        bound = (1.0 - self.gamma) * h_now
        u = command - q
        d = u
        for _ in range(max(self.iterations, 1)):
            here = q + d
            if self._short(q, d, bound) <= TOLERANCE:
                break
            G = self._grad(here)
            # Linearised at q + d: h(q + d) + G (d' - d) >= (1 - gamma) h(q).
            d = self._project(u, G, bound - self.h(here) + G @ d)
        if self._short(q, d, bound) > TOLERANCE and self._short(q, 0.0 * d, bound) <= TOLERANCE:
            lo, hi = 0.0, 1.0                                # holding still keeps the inequality (inside the box)
            for _ in range(BISECTION_STEPS):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if self._short(q, mid * d, bound) <= TOLERANCE else (lo, mid)
            d = lo * d
        return q + d
