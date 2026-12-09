"""S1/A2 seam 4 (slow): the real adapter. A small ACT checkpoint with random weights is written in the LeRobot environment
(tests/make_tiny_checkpoint.py), and the harness scores it through `--policy lerobot:DIR`. This checks the path, not the
policy: LeRobot loads the folder, the harness's image, state and sentence reach `select_action`, six joint targets come
back and the run is scored from simulator state. The image scale (uint8 / 255, channels first) is the one the N1 round-trip
check (`tools/lerobot_check/check_roundtrip.py`) verifies against LeRobot's own loader."""
import json
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

from rll import policy_harness as h
from rll.seeds import DEV_V2

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[1]
FEW = DEV_V2[:2]
# A real fine-tuned SmolVLA LoRA checkpoint (a 2-step local run of tools/kaggle_smolvla.py's recipe); set RLL_SMOLVLA_ADAPTER to its
# pretrained_model folder to run the two tests that need it.
MEASURED = Path(os.environ.get("RLL_SMOLVLA_ADAPTER", "/nonexistent-set-RLL_SMOLVLA_ADAPTER"))


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny_act") / "pretrained_model"
    subprocess.run(["env", "-u", "PYTHONPATH", "uv", "run", "--project", str(ROOT / "tools" / "lerobot_check"), "python",
                    str(ROOT / "tests" / "make_tiny_checkpoint.py"), str(out)], check=True, capture_output=True)
    return out


def _score(tmp_path, *args):
    return h.main(["score", "--runs-dir", str(tmp_path), *args], seed_blocks={"dev": FEW})


def test_a_lerobot_checkpoint_is_scored_through_the_pipe_on_both_tasks(tmp_path, checkpoint):
    code = _score(tmp_path, "--policy", f"lerobot:{checkpoint}", "--task", "lift", "--task", "place", "--paraphrase", "all")
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and result["null_problems"] == []
    assert [(c["task"], c["paraphrase"]) for c in result["cells"]] == [(t, p) for t in ("lift", "place") for p in range(3)]
    assert all(c["n"] == 2 and c["latency_ms"]["calls"] > 0 and c["latency_ms"]["p50"] > 0 for c in result["cells"])


def test_a_folder_that_is_not_a_lerobot_checkpoint_is_a_FAIL_with_the_servers_reason(tmp_path, capfd):
    empty = tmp_path / "empty"
    empty.mkdir()
    code = _score(tmp_path, "--policy", f"lerobot:{empty}", "--task", "lift")
    assert code == 1 and "has no config.json" in capfd.readouterr().err
    assert [p.name for p in tmp_path.iterdir()] == ["empty"]                      # no run folder was written


def test_an_adapter_without_a_base_model_is_a_FAIL_with_the_reason(tmp_path, checkpoint, capfd):
    adapter = tmp_path / "adapter"
    shutil.copytree(checkpoint, adapter)
    (adapter / "adapter_config.json").write_text("{}")
    code = _score(tmp_path, "--policy", f"lerobot:{adapter}", "--task", "lift")
    captured = capfd.readouterr()
    assert code == 1 and "base_model_name_or_path" in captured.err
    assert "Traceback" not in captured.out + captured.err


def test_garbled_adapter_config_is_a_FAIL_without_a_traceback(tmp_path, checkpoint, capfd):
    adapter = tmp_path / "adapter"
    shutil.copytree(checkpoint, adapter)
    (adapter / "adapter_config.json").write_text("{not json")
    code = _score(tmp_path, "--policy", f"lerobot:{adapter}", "--task", "lift")
    captured = capfd.readouterr()
    assert code == 1 and "adapter_config.json" in captured.err
    assert "Traceback" not in captured.out + captured.err


def test_adapter_weights_without_adapter_config_are_a_FAIL_with_the_reason(tmp_path, checkpoint, capfd):
    adapter = tmp_path / "adapter"
    shutil.copytree(checkpoint, adapter)
    (adapter / "adapter_model.safetensors").write_bytes(b"not used")
    code = _score(tmp_path, "--policy", f"lerobot:{adapter}", "--task", "lift")
    captured = capfd.readouterr()
    assert code == 1 and "adapter_model.safetensors" in captured.err and "adapter_config.json" in captured.err
    assert "Traceback" not in captured.out + captured.err


def test_a_config_json_that_is_not_json_is_a_FAIL_not_a_harness_traceback(tmp_path, checkpoint, capfd):
    broken = tmp_path / "broken"
    shutil.copytree(checkpoint, broken)
    (broken / "config.json").write_text("{not json")
    code = _score(tmp_path, "--policy", f"lerobot:{broken}", "--task", "lift")
    captured = capfd.readouterr()
    assert code == 1 and "FAIL" in captured.out and "exit status" in captured.out
    assert "Traceback" not in captured.out                                   # the server's own message is on stderr


def test_a_checkpoint_trained_on_a_gpu_loads_where_there_is_none(tmp_path, checkpoint):
    """S1/A4: a Colab checkpoint saves device 'cuda' in policy_preprocessor.json and failed to load on a CPU-only machine."""
    copy = tmp_path / "gpu_trained"
    shutil.copytree(checkpoint, copy)
    path = copy / "policy_preprocessor.json"
    data = json.loads(path.read_text())
    devices = [s for s in data["steps"] if s.get("registry_name") == "device_processor"]
    assert devices, "the tiny checkpoint has no device step to rewrite"
    for step in devices:
        step["config"]["device"] = "cuda"
    path.write_text(json.dumps(data))
    runs = tmp_path / "runs"
    runs.mkdir()
    code = h.main(["score", "--runs-dir", str(runs), "--policy", f"lerobot:{copy}", "--task", "lift"], seed_blocks={"dev": FEW})
    assert code == 0


@pytest.mark.skipif(not MEASURED.is_dir(), reason="measured SmolVLA adapter checkpoint is not present")
def test_the_measured_smolvla_adapter_is_scored_through_the_harness(tmp_path):
    code = _score(tmp_path, "--policy", f"lerobot:{MEASURED}", "--task", "lift")
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "result.json").read_text())
    (cell,) = result["cells"]
    assert code == 0 and cell["n"] == 2 and cell["latency_ms"]["calls"] > 0


@pytest.mark.skipif(not MEASURED.is_dir(), reason="measured SmolVLA adapter checkpoint is not present")
def test_the_measured_adapter_is_deterministic_when_torch_is_seeded_before_each_chunk():
    script = textwrap.dedent(f"""
        import importlib.util, sys, time
        from pathlib import Path
        import torch
        server_path = Path({str(ROOT / 'tools' / 'lerobot_policy_server.py')!r})
        spec = importlib.util.spec_from_file_location('server', server_path)
        server = importlib.util.module_from_spec(spec)
        sys.modules['server'] = server
        spec.loader.exec_module(server)
        torch_module, policy, pre, post, camera_key, state_key = server.load({str(MEASURED)!r}, None, 'cpu')
        batch = {{state_key: torch.zeros(6), camera_key: torch.zeros(3, 96, 128),
                  'task': 'Pick up the green cube and lift it.'}}
        actions, seconds = [], []
        for _ in range(2):
            policy.reset()
            torch.manual_seed(123)
            started = time.perf_counter()
            with torch.no_grad():
                actions.append(post(policy.select_action(pre(batch))).detach().cpu())
            seconds.append(time.perf_counter() - started)
        difference = torch.max(torch.abs(actions[0] - actions[1])).item()
        print(f'DETERMINISM_MAX_DIFF={{difference}}')
        print(f'CHUNK_SECONDS={{seconds[0]}}')
        assert difference == 0.0
    """)
    result = subprocess.run(
        ["env", "-u", "PYTHONPATH", "uv", "run", "--project", str(ROOT / "tools" / "lerobot_check"),
         "python", "-c", script],
        env={**__import__("os").environ, "HF_HUB_OFFLINE": "1"}, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DETERMINISM_MAX_DIFF=0.0" in result.stdout
