"""S1/A2 seam 4 (slow): the real adapter. A small ACT checkpoint with random weights is written in the LeRobot environment
(tests/make_tiny_checkpoint.py), and the harness scores it through `--policy lerobot:DIR`. This checks the path, not the
policy: LeRobot loads the folder, the harness's image, state and sentence reach `select_action`, six joint targets come
back and the run is scored from simulator state. The image scale (uint8 / 255, channels first) is the one the N1 round-trip
check (`tools/lerobot_check/check_roundtrip.py`) verifies against LeRobot's own loader."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from rll import policy_harness as h
from rll.seeds import DEV_V2

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[1]
FEW = DEV_V2[:2]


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


def test_a_lora_adapter_folder_is_refused_by_name_not_loaded_wrongly(tmp_path, checkpoint, capfd):
    adapter = tmp_path / "adapter"
    shutil.copytree(checkpoint, adapter)
    (adapter / "adapter_config.json").write_text("{}")
    code = _score(tmp_path, "--policy", f"lerobot:{adapter}", "--task", "lift")
    assert code == 1 and "holds a LoRA adapter" in capfd.readouterr().err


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
