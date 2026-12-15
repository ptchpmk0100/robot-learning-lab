"""tools/lerobot_policy_server.py: LEROBOT_FP32_EXPERT=1 builds the expert in fp32 at serving too (default off).

Training with tools/smolvla_fp32_expert.py saves fp32 weights; a server that builds the policy in bf16 and loads them would round every
small change back to the base value at load (found by review, R0 of docs/BARS.md). The env var reaches the server through the harness
(`env -u PYTHONPATH uv run ...` inherits the environment)."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lerobot_policy_server", ROOT / "tools" / "lerobot_policy_server.py")
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)


def test_default_is_off():
    called = []
    assert server.fp32_expert_from_env({}, lambda: called.append(1)) is False and called == []
    assert server.fp32_expert_from_env({server.FP32_EXPERT_ENV: "0"}, lambda: called.append(1)) is False and called == []


def test_one_turns_it_on_and_applies_once():
    called = []
    assert server.fp32_expert_from_env({server.FP32_EXPERT_ENV: "1"}, lambda: called.append(1)) is True and called == [1]


def test_other_values_are_refused_loudly():
    with pytest.raises(SystemExit) as error:
        server.fp32_expert_from_env({server.FP32_EXPERT_ENV: "yes"}, lambda: None)
    assert "FAIL" in str(error.value) and server.FP32_EXPERT_ENV in str(error.value)


def test_serve_applies_the_patch_before_the_policy_is_built(monkeypatch):
    order = []
    monkeypatch.setenv(server.FP32_EXPERT_ENV, "1")
    monkeypatch.setattr(server, "isolate_protocol_stdout", lambda: None)
    monkeypatch.setattr(server, "_apply_fp32_expert", lambda: order.append("patch"))

    def fake_load(*args, **kwargs):
        order.append("load")
        raise RuntimeError("stop here")

    monkeypatch.setattr(server, "load", fake_load)
    with pytest.raises(RuntimeError):
        server.serve("ckpt", None)
    assert order == ["patch", "load"]
