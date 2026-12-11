"""Real-time chunking (D4, P5-06): training-free guided inpainting of a flow policy's next chunk toward the chunk already
playing, after Black, Galliker and Levine 2025, "Real-Time Execution of Action Chunking Flow Policies" (arXiv
2506.07339). Formulas copied from the arXiv HTML page, read on 2026-12-10:

- Eq. 3, the one-step estimate of the clean chunk: A1 = A + (1 - tau) v(A, o, tau).
- Eq. 2 and Algorithm 1 (lines 27-30), the guided velocity:
  v_guided = v + min(beta, (1 - tau) / (tau r2)) * [(Y - A1)^T diag(W) dA1/dA], integrated by Euler steps of 1/n.
- Eq. 4: r2 = (1 - tau)^2 / (tau^2 + (1 - tau)^2). At tau = 0 the limit is infinite and is clipped to beta.
- Eq. 5, the soft mask: W_i = 1 for i < d; c_i (e^c_i - 1) / (e - 1) for d <= i < H - s; 0 for i >= H - s, with
  c_i = (H - s - i) / (H - s - d + 1).
The paper's default beta is 5. Time runs from tau = 0 (noise) to 1 (the chunk), as `rll.flow_sampler` has it.

Y is the previous chunk's moves for the steps the new chunk covers (the old chunk shifted by the s steps played since it
was asked for), in flow space and in the new chunk's frame; it may be shorter than H and is padded with weight 0.
The first d moves of the new chunk are played before it lands, so they are the frozen ones: the result carries them
exactly (Y[:d]), whatever the guidance did.

The velocity function must also give the VJP: `velocity_fn.vjp(obs, a, t, e)` -> (v, e^T dv/da), or pass `vjp=`."""
from __future__ import annotations

import math

import numpy as np

from rll.async_policy import BETA


def soft_mask(d: int, s: int, horizon: int) -> np.ndarray:
    """Eq. 5: the weights W_i of the previous chunk, i = 0 .. horizon - 1."""
    i = np.arange(horizon, dtype=float)
    c = (horizon - s - i) / (horizon - s - d + 1)
    decay = c * (np.exp(c) - 1.0) / (math.e - 1.0)
    return np.where(i < d, 1.0, np.where(i < horizon - s, decay, 0.0))


def guidance_limit(tau: float, beta: float) -> float:
    """min(beta, (1 - tau) / (tau r2)) of Eq. 2 with r2 of Eq. 4; beta at tau = 0, where the ratio is infinite."""
    if tau <= 0.0:
        return float(beta)
    r2 = (1.0 - tau) ** 2 / (tau ** 2 + (1.0 - tau) ** 2)
    return float(min(beta, (1.0 - tau) / (tau * r2)))


def guided_chunk(velocity_fn, obs, previous_tail, d: int, horizon: int, weights, beta: float, *, noise, steps: int,
                 vjp=None) -> np.ndarray:
    """The next chunk (1, H, A) in flow space, sampled from `noise` in `steps` Euler steps with guided inpainting.

    `d`: the delay in control steps (moves frozen); `horizon`: s, the steps played per request; `weights`: the mask W
    (None for Eq. 5's soft mask); `beta`: the guidance limit (0 turns guidance off, giving plain sampling)."""
    noise = np.asarray(noise, np.float32)
    chunk = noise.shape[1]
    if d != int(d) or d < 0 or horizon != int(horizon) or not 1 <= horizon <= chunk or d >= horizon \
            or horizon + d > chunk:
        raise ValueError(f"need 0 <= d < s and s + d <= {chunk}; got d = {d}, s = {horizon}")
    y = np.zeros(noise.shape[1:], np.float32)
    tail = np.asarray(previous_tail, np.float32)[:chunk]
    if len(tail) < d:
        raise ValueError(f"the previous chunk gives {len(tail)} moves, fewer than the {d} frozen ones")
    y[:len(tail)] = tail
    w = soft_mask(d, horizon, chunk) if weights is None else np.asarray(weights, float)
    w = np.where(np.arange(chunk) < len(tail), w, 0.0).astype(np.float32)[None, :, None]
    vjp = vjp or getattr(velocity_fn, "vjp", None)

    def guide(a, t, v):
        tau = float(t[0])
        limit = guidance_limit(tau, beta)
        if limit == 0.0 or not w.any():
            return v
        a1 = a + np.float32(1.0 - tau) * v                       # Eq. 3
        e = ((y[None] - a1) * w).astype(np.float32)              # Algorithm 1, line 28
        _, e_dv = vjp(obs, a, t, e)
        g = e + np.float32(1.0 - tau) * np.asarray(e_dv, np.float32)   # e^T dA1/dA = e + (1 - tau) e^T dv/dA (line 29)
        return (v + np.float32(limit) * g).astype(np.float32)   # line 30

    from rll.flow_sampler import sample
    out = sample(velocity_fn, obs, noise, steps, guide=guide)
    out[:, :d] = y[:d]
    return out


class TorchVelocity:
    """A torch module's `velocity(obs, a, t)` as a numpy `velocity_fn`, with the VJP by autograd (the Python reference)."""

    def __init__(self, net) -> None:
        self.net = net.eval()

    def _inputs(self, obs, a, t):
        import torch
        return (torch.as_tensor(np.asarray(obs, np.float32)), torch.as_tensor(np.asarray(a, np.float32)),
                torch.as_tensor(np.asarray(t, np.float32)))

    def __call__(self, obs, a, t) -> np.ndarray:
        import torch
        with torch.no_grad():
            return self.net.velocity(*self._inputs(obs, a, t)).numpy()

    def vjp(self, obs, a, t, e):
        import torch
        o, a, t = self._inputs(obs, a, t)
        a.requires_grad_(True)
        v = self.net.velocity(o, a, t)
        (g,) = torch.autograd.grad(v, a, torch.as_tensor(np.asarray(e, np.float32)))
        return v.detach().numpy(), g.numpy()


class FlowChunks:
    """A flow policy as the executor's chunk function: `__call__(x)` samples plainly from the fixed noise (what
    `policy.onnx` computes), `guided(x, previous, d, s)` samples with guided inpainting toward `previous` (moves in metres
    and closed logits, as the network outputs them). Both return (1, H, 4) in contract-v2 units."""

    def __init__(self, velocity_fn, noise, steps: int, y_mean, y_std, closed_scale: float, beta: float = BETA,
                 weights=None) -> None:
        self.velocity_fn, self.noise, self.steps = velocity_fn, np.asarray(noise, np.float32), int(steps)
        self.y_mean, self.y_std, self.closed_scale = y_mean, y_std, float(closed_scale)
        self.beta, self.weights = float(beta), weights
        if self.noise.ndim == 2:
            self.noise = self.noise[None]

    def __call__(self, x) -> np.ndarray:
        from rll.flow_sampler import sample, to_actions
        a = sample(self.velocity_fn, x, np.repeat(self.noise, len(x), axis=0), self.steps)
        return to_actions(a, self.y_mean, self.y_std, self.closed_scale)

    def guided(self, x, previous, d: int, s: int) -> np.ndarray:
        from rll.flow_sampler import from_actions, to_actions
        tail = from_actions(previous, self.y_mean, self.y_std, self.closed_scale)
        a = guided_chunk(self.velocity_fn, x, tail, d, s, self.weights, self.beta, noise=self.noise, steps=self.steps)
        return to_actions(a, self.y_mean, self.y_std, self.closed_scale)
