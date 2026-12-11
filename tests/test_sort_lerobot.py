"""Slow: the two-camera path with real LeRobot. A tiny random-weight ACT with the sorting task's two cameras
(tests/make_tiny_checkpoint.py --sort) is scored by the sorting harness through the real server. This checks the path, not a
policy. The SmolVLA test needs RLL_SMOLVLA_ADAPTER (a LoRA pretrained_model folder): its saved rename map is rewritten in a
copy to front -> camera1, wrist -> camera2, so it checks loading and feeding two cameras, not a trained two-camera model."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from rll import sort_harness as s
from rll.seeds import SORT_DEV_SEEDS

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[1]
MEASURED = Path(os.environ.get("RLL_SMOLVLA_ADAPTER", "/nonexistent-set-RLL_SMOLVLA_ADAPTER"))
BOTH_FED = {"observation.images.front": "front", "observation.images.wrist": "wrist"}


def _tiny(out, *flags):
    subprocess.run(["env", "-u", "PYTHONPATH", "uv", "run", "--project", str(ROOT / "tools" / "lerobot_check"), "python",
                    str(ROOT / "tests" / "make_tiny_checkpoint.py"), str(out), *flags], check=True, capture_output=True)
    return out


def _score(runs, checkpoint, *args):
    return s.main(["score", "--runs-dir", str(runs), "--policy", f"lerobot:{checkpoint}", *args],
                  seed_blocks={"dev": SORT_DEV_SEEDS[:1]}, max_steps=6)


def test_a_two_camera_act_checkpoint_is_scored_with_the_execution_option(tmp_path):
    checkpoint = _tiny(tmp_path / "act", "--sort")
    runs = tmp_path / "runs"
    assert _score(runs, checkpoint, "--n-action-steps", "2") == 0
    (folder,) = runs.iterdir()
    result = json.loads((folder / "result.json").read_text())
    assert result["camera_map"] == BOTH_FED and result["execution"] == {"n_action_steps": 2}
    assert [t["latency_ms"]["calls"] for t in result["trays"]] == [6, 6, 6]


def test_a_checkpoint_that_needs_another_camera_is_a_FAIL_and_writes_no_folder(tmp_path, capfd):
    checkpoint = _tiny(tmp_path / "old")                     # the one-camera lift/place checkpoint: needs `policy`
    runs = tmp_path / "runs"
    assert _score(runs, checkpoint) == 1
    captured = capfd.readouterr()
    assert "needs a camera the request lacks" in captured.err and "observation.images.policy" in captured.err
    assert "FAIL" in captured.out and not runs.exists()


@pytest.mark.skipif(not MEASURED.is_dir(), reason="measured SmolVLA adapter checkpoint is not present")
def test_smolvla_is_fed_both_cameras_through_its_rename_map(tmp_path):
    checkpoint = tmp_path / "smolvla"
    shutil.copytree(MEASURED, checkpoint)
    path = checkpoint / "policy_preprocessor.json"
    data = json.loads(path.read_text())
    (step,) = [x for x in data["steps"] if x.get("registry_name") == "rename_observations_processor"]
    step["config"]["rename_map"] = {"observation.images.front": "observation.images.camera1",
                                    "observation.images.wrist": "observation.images.camera2"}
    path.write_text(json.dumps(data))
    runs = tmp_path / "runs"
    assert _score(runs, checkpoint, "--tray", "left") == 0
    (folder,) = runs.iterdir()
    result = json.loads((folder / "result.json").read_text())
    assert result["camera_map"] == BOTH_FED and result["trays"][0]["latency_ms"]["calls"] == 6
