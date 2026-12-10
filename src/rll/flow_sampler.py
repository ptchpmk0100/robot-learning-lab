"""The host sampler of the flow policy (P5): Euler steps from t = 0 (noise) to t = 1 (a chunk) over any velocity function,
so the async executor, real-time chunking and the C++ mirror loop `velocity.onnx` the way `policy.onnx` loops it inside
its graph.

`sample(velocity_fn, obs, noise, steps, guide=None)`: `velocity_fn(obs, a, t)` takes the raw observations (B, n), the
current chunk in flow space (B, H, 4) and the time (B,) and returns the velocity (B, H, 4). `guide(a, t, v)`, if given,
returns the velocity actually used at that step (real-time chunking steers there). The result is in flow space: moves
normalised by the policy's `y_mean`/`y_std`, the closed channel in [-1, 1]; `to_actions` maps it to the contract-v2
output (moves in metres, closed logit) with the numbers `run.json` records under `flow`."""
from __future__ import annotations

import numpy as np


def sample(velocity_fn, obs, noise, steps: int, guide=None) -> np.ndarray:
    a = np.array(noise, dtype=np.float32, copy=True)
    dt = np.float32(1.0 / steps)
    for k in range(steps):
        t = np.full(len(a), k / steps, dtype=np.float32)       # float32(k / steps), as the unrolled graph has it
        v = velocity_fn(obs, a, t)
        if guide is not None:
            v = guide(a, t, v)
        a = (a + v * dt).astype(np.float32)
    return a


def to_actions(a, y_mean, y_std, closed_scale: float) -> np.ndarray:
    """Flow-space chunk -> moves in metres and the closed logit, as `FlowNet.forward` does inside `policy.onnx`."""
    a = np.asarray(a, np.float32)
    return np.concatenate([a[..., :3] * np.asarray(y_std, np.float32) + np.asarray(y_mean, np.float32),
                           a[..., 3:] * np.float32(closed_scale)], axis=-1)


def from_actions(actions, y_mean, y_std, closed_scale: float) -> np.ndarray:
    """The inverse of `to_actions` (a chunk already played, mapped back into flow space)."""
    actions = np.asarray(actions, np.float32)
    return np.concatenate([(actions[..., :3] - np.asarray(y_mean, np.float32)) / np.asarray(y_std, np.float32),
                           actions[..., 3:] / np.float32(closed_scale)], axis=-1)


class OnnxVelocity:
    """`velocity.onnx` under ONNX Runtime, callable as a `velocity_fn`."""

    def __init__(self, path, threads: int | None = None) -> None:
        import onnxruntime as ort
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def __call__(self, obs, a, t) -> np.ndarray:
        return self._session.run(["velocity"], {"observation": np.asarray(obs, np.float32),
                                                "noisy_actions": np.asarray(a, np.float32),
                                                "time": np.asarray(t, np.float32)})[0]
