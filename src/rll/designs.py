"""Swappable policy designs (C1). A design is a network and its loss behind one contract: the model maps raw observations
(B, 6; G1's place policy has 9, the width is read from the data) to raw action chunks (B, CHUNK, 4) (moves in metres and a closed logit), normalisation inside, exactly the
contract of `teleop_il.policy_v2`, so `PolicyV2`, the ONNX export and the scorer take any design unchanged.

A design provides `build(x_mean, x_std, y_mean, y_std, chunk, hidden)` and `loss(model, x, y)` (x raw observations,
y raw labels (B, CHUNK, 4); a design that needs normalised targets takes them from the model's own buffers)."""
from __future__ import annotations

import numpy as np
from teleop_il import policy_v2 as pv


def _wide_mlp_class():
    """The foundation's MLP (same layers and normalisation) for an observation of another width than 6."""
    from torch import nn

    class WideMlp(pv._model_class()):
        def __init__(self, x_mean, x_std, y_mean, y_std, chunk: int, hidden: int) -> None:
            super().__init__(x_mean, x_std, y_mean, y_std, chunk, hidden)
            self.net[0] = nn.Linear(len(x_mean), hidden)

    return WideMlp


class _Mlp:
    """The foundation's state MLP and its loss (L1 on normalised moves plus binary cross-entropy on the closed logit)."""
    default_width = 256

    @staticmethod
    def build(x_mean, x_std, y_mean, y_std, chunk, hidden):
        if len(x_mean) == pv.OBS_SIZE:                 # the foundation's own class, so C1's results do not move
            return pv._model_class()(x_mean, x_std, y_mean, y_std, chunk, hidden)
        return _wide_mlp_class()(x_mean, x_std, y_mean, y_std, chunk, hidden)

    @staticmethod
    def loss(model, x, y):
        import torch
        out = model.normalized(x)
        target_moves = (y[..., :3] - model.y_mean) / model.y_std
        return (out[..., :3] - target_moves).abs().mean() + torch.nn.BCEWithLogitsLoss()(out[..., 3], y[..., 3])


from rll.act_design import Act
from rll.flow_design import Flow

_DESIGNS = {"mlp": _Mlp, "act": Act, "flow": Flow}
NAMES = tuple(_DESIGNS)


def export_extra(name: str, model, folder) -> dict | None:
    """Files a design writes beside policy.onnx (the flow design's velocity.onnx); what run.json records under the
    design's name, or None for a design that writes nothing more."""
    hook = getattr(_DESIGNS[name], "export_extra", None)
    return hook(model, folder) if hook else None


def train(name: str, x, y, epochs: int = 200, seed: int = 0, chunk: int = pv.CHUNK, hidden: int | None = None, lr: float = 1e-3,
          batch_size: int = 256, progress=None) -> pv.TrainResult:
    """Behaviour cloning of design `name` on features `x` and labels `y`; the loop of `teleop_il.policy_v2.train`
    (same seeding order, batches and optimiser), so the MLP trains to the same weights. `progress(epoch, loss)`, if given,
    is called after every epoch."""
    import torch
    design = _DESIGNS[name]
    torch.manual_seed(seed)
    moves = y[..., :3].reshape(-1, 3)
    model = design.build(x.mean(0), np.maximum(x.std(0), pv._X_FLOOR), moves.mean(0),
                         np.maximum(moves.std(0), pv._Y_FLOOR), chunk, hidden or design.default_width)
    xt, yt = torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        losses = [float(design.loss(model, xt, yt))]
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(xt), generator=gen)
        total, n = 0.0, 0
        for i in range(0, len(xt), batch_size):
            idx = order[i:i + batch_size]
            loss = design.loss(model, xt[idx], yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item() * len(idx), n + len(idx)
        losses.append(total / n)
        if progress:
            progress(epoch, losses[-1])
    model.eval()
    return pv.TrainResult(model=model, losses=losses)
