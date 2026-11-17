"""An ACT-style policy network (C1) for the state policy: a transformer encoder-decoder that predicts the whole action
chunk at once from learned queries, trained as a conditional VAE.

Training: a small transformer reads the state and the true chunk and gives a latent z (posterior); the encoder reads the
state token and a latent token, the decoder turns 20 learned queries into the chunk; the loss is L1 on normalised moves,
cross-entropy on the closed logit and `KL_WEIGHT` times the KL of the posterior from a unit Gaussian. Inference: z = 0 and
no chunk is read, so the ONNX graph takes the observation alone and is deterministic (contract v2 of `policy_v2`)."""
from __future__ import annotations

import torch
from torch import nn

LATENT = 32
KL_WEIGHT = 10.0                     # ACT's default
D_MODEL, HEADS, FF, LAYERS = 128, 4, 256, 2


def _encoder(d_model: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(d_model, HEADS, FF, dropout=0.0, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)


class ActNet(nn.Module):
    def __init__(self, x_mean, x_std, y_mean, y_std, chunk: int, d_model: int = D_MODEL, obs_size: int = 6,
                 action_size: int = 4) -> None:
        super().__init__()
        for name, value in (("x_mean", x_mean), ("x_std", x_std), ("y_mean", y_mean), ("y_std", y_std)):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))
        self.chunk, self.d_model = chunk, d_model
        # posterior: [cls, state, chunk tokens] -> (mu, logvar)
        self.post_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.post_state = nn.Linear(obs_size, d_model)
        self.post_action = nn.Linear(action_size, d_model)
        self.post_pos = nn.Parameter(torch.randn(1, chunk + 2, d_model) * 0.02)
        self.post_encoder = _encoder(d_model)
        self.post_head = nn.Linear(d_model, 2 * LATENT)
        # policy: encoder over [latent, state], decoder from learned queries
        self.state_in = nn.Linear(obs_size, d_model)
        self.latent_in = nn.Linear(LATENT, d_model)
        self.enc_pos = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.encoder = _encoder(d_model)
        self.queries = nn.Parameter(torch.randn(1, chunk, d_model) * 0.02)
        layer = nn.TransformerDecoderLayer(d_model, HEADS, FF, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, LAYERS)
        self.out = nn.Linear(d_model, action_size)

    def _decode(self, obs_n, z):
        tokens = torch.stack([self.latent_in(z), self.state_in(obs_n)], dim=1) + self.enc_pos
        memory = self.encoder(tokens)
        queries = self.queries + torch.zeros_like(obs_n[:, :1, None])      # (B, chunk, d); B stays a dynamic dimension
        return self.out(self.decoder(queries, memory))

    def normalized(self, obs):                       # inference: z = 0, nothing but the observation is read
        obs_n = (obs - self.x_mean) / self.x_std
        return self._decode(obs_n, torch.zeros_like(obs_n[:, :1]).repeat(1, LATENT))

    def forward(self, obs):                          # raw observation in; moves in metres and the closed logit out
        out = self.normalized(obs)
        return torch.cat([out[..., :3] * self.y_std + self.y_mean, out[..., 3:]], dim=-1)

    def training_pass(self, obs, target):
        """Prediction with z sampled from the posterior of (obs, target); target: normalised moves and closed (0/1)."""
        obs_n = (obs - self.x_mean) / self.x_std
        tokens = torch.cat([self.post_cls.expand(len(obs_n), -1, -1), self.post_state(obs_n)[:, None],
                            self.post_action(target)], dim=1) + self.post_pos
        mu, logvar = self.post_head(self.post_encoder(tokens)[:, 0]).chunk(2, dim=-1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self._decode(obs_n, z), mu, logvar


class Act:
    """The `rll.designs` entry for `ActNet`."""
    default_width = D_MODEL

    @staticmethod
    def build(x_mean, x_std, y_mean, y_std, chunk, hidden):
        return ActNet(x_mean, x_std, y_mean, y_std, chunk, d_model=hidden)

    @staticmethod
    def loss(model, x, y):
        target = torch.cat([(y[..., :3] - model.y_mean) / model.y_std, y[..., 3:]], dim=-1)
        out, mu, logvar = model.training_pass(x, target)
        kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(-1)).mean()
        return ((out[..., :3] - target[..., :3]).abs().mean()
                + nn.functional.binary_cross_entropy_with_logits(out[..., 3], y[..., 3]) + KL_WEIGHT * kl)
