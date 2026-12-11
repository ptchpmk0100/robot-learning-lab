"""P5 risk 1 spike (P5-01): can one guided denoising step of real-time chunking, which needs a vector-Jacobian product
through the velocity network, be exported to ONNX and agree with PyTorch?

    env -u PYTHONPATH uv run python scripts/spike_guided_vjp_onnx.py

The step (the shape of the guided inpainting of Black et al. 2025, arXiv 2506.07339; the guidance weight schedule is not
part of this question): v = v(a, t); a1 = a + (1 - t) v (the predicted clean chunk); e = w * (y - a1) (w the soft mask, y
the frozen chunk); g = e^T d a1 / d a (the VJP); out = v + c g. An untrained `FlowNet` of ACT size, so no training.
Each way of writing the VJP (`torch.func.vjp`, `torch.autograd.grad`) is tried with the exporter the repo uses
(`torch.onnx.export(..., dynamo=True)`); for each, the script prints whether it exported and the largest ONNX Runtime -
PyTorch difference on 50 random inputs. PASS (exit 0) if at least one way exports and agrees within 1e-4; FAIL, exit 1,
otherwise. Nothing is written outside a temporary directory."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

TOLERANCE = 1e-4
CHUNK, ACTION, OBS = 20, 4, 6


def _net():
    from rll.flow_design import FlowNet
    torch.manual_seed(0)
    return FlowNet(np.zeros(OBS), np.ones(OBS), np.zeros(3), np.ones(3), CHUNK).eval()


class GuidedFunc(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, observation, a, time, frozen, weights, scale):
        def a1_of(x):
            v = self.net.velocity(observation, x, time)
            return x + (1.0 - time)[:, None, None] * v, v
        a1, vjp_fn, v = torch.func.vjp(a1_of, a, has_aux=True)
        (g,) = vjp_fn(weights * (frozen - a1))
        return v + scale[:, None, None] * g


class GuidedAutograd(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, observation, a, time, frozen, weights, scale):
        with torch.enable_grad():
            x = a.detach().requires_grad_(True)
            v = self.net.velocity(observation, x, time)
            a1 = x + (1.0 - time)[:, None, None] * v
            (g,) = torch.autograd.grad(a1, x, grad_outputs=weights * (frozen - a1).detach())
        return v.detach() + scale[:, None, None] * g


def _inputs(n, rng):
    obs = rng.standard_normal((n, OBS)).astype(np.float32)
    a = rng.standard_normal((n, CHUNK, ACTION)).astype(np.float32)
    t = rng.uniform(0.0, 1.0, n).astype(np.float32)
    frozen = rng.standard_normal((n, CHUNK, ACTION)).astype(np.float32)
    weights = np.broadcast_to(np.linspace(1.0, 0.0, CHUNK, dtype=np.float32)[None, :, None], (n, CHUNK, ACTION)).copy()
    scale = rng.uniform(0.0, 5.0, n).astype(np.float32)
    return obs, a, t, frozen, weights, scale


NAMES = ["observation", "a", "time", "frozen", "weights", "scale"]


def _try(name, module, folder):
    import onnxruntime as ort
    example = tuple(torch.as_tensor(v) for v in _inputs(2, np.random.default_rng(1)))
    batch = torch.export.Dim("batch", min=1, max=4096)
    path = Path(folder) / f"{name}.onnx"
    try:
        program = torch.onnx.export(module, example, input_names=NAMES, output_names=["velocity"],
                                    dynamic_shapes=tuple({0: batch} for _ in NAMES), dynamo=True)
        program.save(str(path))
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as err:  # noqa: BLE001  the answer to the spike, printed, not raised
        first = str(err).strip().splitlines()[0][:200] if str(err).strip() else ""
        print(f"{name}: export FAILED ({type(err).__name__}: {first})")
        return None
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(50):
        inputs = _inputs(1 + int(rng.integers(0, 8)), rng)
        got = session.run(["velocity"], dict(zip(NAMES, inputs)))[0]
        want = module(*(torch.as_tensor(v) for v in inputs)).detach().numpy()
        worst = max(worst, float(np.abs(got - want).max()))
    print(f"{name}: exported; max ONNX - PyTorch difference over 50 random inputs {worst:.2e} (tolerance {TOLERANCE:.0e})")
    return worst


def main() -> int:
    net = _net()
    for p in net.parameters():
        p.requires_grad_(False)                                # gradients flow to the chunk only
    print(f"torch {torch.__version__}")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, cls in (("torch.func.vjp", GuidedFunc), ("torch.autograd.grad", GuidedAutograd)):
            results[name] = _try(name, cls(net).eval(), tmp)
    good = [n for n, d in results.items() if d is not None and d <= TOLERANCE]
    print(f"PASS: exports and agrees: {', '.join(good)}" if good else "FAIL: no way of writing the guided step exported "
          "and agreed within 1e-4")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
