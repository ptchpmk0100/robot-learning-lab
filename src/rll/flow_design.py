"""A flow-matching policy network (C2, P5): the ACT encoder/decoder pieces with the learned queries replaced by the noisy
action tokens plus a time embedding, trained on the rectified-flow (linear) path.

Flow space: normalised moves (by the model's `y_mean`/`y_std`) and the closed flag as -1/+1. A training example draws
t ~ U(0, 1) and noise e ~ N(0, 1) and sets a_t = (1 - t) e + t a. The network predicts the clean chunk a_hat (L1 loss,
as ACT's), and the velocity is (a_hat - a_t) / (1 - t), the rectified-flow velocity a - e when a_hat = a. Why not regress
a - e directly: on the 3-demo overfit check (`scripts/flow_overfit_drift.py`, 40 epochs) that version's moves had 1.044
of the mean predictor's error, worse than ignoring the input; the step budget of the gate is the same order.
Inference (`forward`, what `policy.onnx` holds): `STEPS` Euler steps from t = 0 to 1, starting from one fixed noise chunk
drawn once from a generator with seed `NOISE_SEED` and stored as a buffer, so the graph takes the observation alone and
is deterministic (contract v2). The closed logit is `CLOSED_SCALE` times the closed channel. Every episode therefore
starts from the same noise.

A second export, `velocity.onnx` ((observation, noisy_actions, time) -> velocity), lets the host run the sampler
(`rll.flow_sampler`) for asynchronous execution and real-time chunking; `noise.npy` holds the baked noise."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rll.act_design import D_MODEL, FF, HEADS, LAYERS, _encoder

STEPS = 10
NOISE_SEED = 0
CLOSED_SCALE = 4.0                   # closed channel +-1 -> logit +-4 (probability 0.98 / 0.02)
TIME_FREQUENCIES = 16
MIN_REMAINING = 0.05                 # floor of 1 - t in the velocity (never reached by the sampler: 1 - t >= 1/STEPS)


class FlowNet(nn.Module):
    def __init__(self, x_mean, x_std, y_mean, y_std, chunk: int, d_model: int = D_MODEL, obs_size: int = 6,
                 action_size: int = 4) -> None:
        super().__init__()
        for name, value in (("x_mean", x_mean), ("x_std", x_std), ("y_mean", y_mean), ("y_std", y_std)):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))
        self.register_buffer("noise", torch.randn(1, chunk, action_size,
                                                  generator=torch.Generator().manual_seed(NOISE_SEED)))
        self.register_buffer("frequencies", torch.exp(torch.linspace(0.0, math.log(1000.0), TIME_FREQUENCIES)))
        self.chunk, self.d_model = chunk, d_model
        self.state_in = nn.Linear(obs_size, d_model)
        self.time_in = nn.Sequential(nn.Linear(2 * TIME_FREQUENCIES, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.enc_pos = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.encoder = _encoder(d_model)
        self.action_in = nn.Linear(action_size, d_model)
        self.action_pos = nn.Parameter(torch.randn(1, chunk, d_model) * 0.02)
        layer = nn.TransformerDecoderLayer(d_model, HEADS, FF, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, LAYERS)
        self.out = nn.Linear(d_model, action_size)

    def denoise(self, obs, a, t):
        """Raw observations (B, n), chunk a_t in flow space (B, H, 4), time (B,) -> predicted clean chunk (B, H, 4)."""
        obs_n = (obs - self.x_mean) / self.x_std
        angles = t[:, None] * self.frequencies
        time = self.time_in(torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1))
        memory = self.encoder(torch.stack([time, self.state_in(obs_n)], dim=1) + self.enc_pos)
        tokens = self.action_in(a) + self.action_pos + time[:, None]
        return self.out(self.decoder(tokens, memory))

    def velocity(self, obs, a, t):
        """The rectified-flow velocity (a_hat - a_t) / (1 - t) of the predicted clean chunk; the Euler steps stop at
        t = 1 - 1/STEPS, and the floor only keeps a query at t near 1 finite."""
        return (self.denoise(obs, a, t) - a) / (1.0 - t).clamp_min(MIN_REMAINING)[:, None, None]

    def sample(self, obs):
        """The chunk in flow space after `STEPS` Euler steps from the baked noise (`rll.flow_sampler.sample` in torch)."""
        a = self.noise + torch.zeros_like(obs[:, :1, None])          # (B, H, 4); B stays a dynamic dimension
        zero_t = torch.zeros_like(obs[:, 0])
        dt = 1.0 / STEPS
        for k in range(STEPS):
            a = a + self.velocity(obs, a, zero_t + k / STEPS) * dt
        return a

    def normalized(self, obs):
        a = self.sample(obs)
        return torch.cat([a[..., :3], a[..., 3:] * CLOSED_SCALE], dim=-1)

    def forward(self, obs):                          # raw observation in; moves in metres and the closed logit out
        out = self.normalized(obs)
        return torch.cat([out[..., :3] * self.y_std + self.y_mean, out[..., 3:]], dim=-1)


class _Velocity(nn.Module):
    def __init__(self, net: FlowNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, observation, noisy_actions, time):
        return self.net.velocity(observation, noisy_actions, time)


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Flow:
    """The `rll.designs` entry for `FlowNet`."""
    default_width = D_MODEL

    @staticmethod
    def build(x_mean, x_std, y_mean, y_std, chunk, hidden):
        return FlowNet(x_mean, x_std, y_mean, y_std, chunk, d_model=hidden, obs_size=len(x_mean))

    @staticmethod
    def loss(model, x, y):
        a = torch.cat([(y[..., :3] - model.y_mean) / model.y_std, 2.0 * y[..., 3:] - 1.0], dim=-1)
        e = torch.randn_like(a)
        t = torch.rand(len(a))
        a_t = (1.0 - t[:, None, None]) * e + t[:, None, None] * a
        return (model.denoise(x, a_t, t) - a).abs().mean()

    @staticmethod
    def export_extra(model, folder) -> dict:
        """Write velocity.onnx and noise.npy into `folder`; return what run.json records under `flow`."""
        folder = Path(folder)
        path = folder / "velocity.onnx"
        if path.exists():
            raise FileExistsError(f"{path} exists; exports go to new files")
        batch = torch.export.Dim("batch", min=1, max=4096)
        obs_size = len(model.x_mean)
        example = (torch.zeros(2, obs_size), torch.zeros(2, model.chunk, model.noise.shape[-1]), torch.full((2,), 0.5))
        program = torch.onnx.export(_Velocity(model).eval(), example, input_names=["observation", "noisy_actions", "time"],
                                    output_names=["velocity"], dynamic_shapes=({0: batch}, {0: batch}, {0: batch}),
                                    dynamo=True)
        program.save(str(path))
        np.save(folder / "noise.npy", model.noise.numpy()[0])
        return {"steps": STEPS, "noise_seed": NOISE_SEED, "closed_scale": CLOSED_SCALE,
                "y_mean": model.y_mean.tolist(), "y_std": model.y_std.tolist(),
                "noise_sha256": _sha256(folder / "noise.npy"), "velocity_onnx_sha256": _sha256(path)}
