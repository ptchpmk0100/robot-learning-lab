from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "frame_check.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("frame_check", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def synthetic_frames():
    episode_index = np.repeat([0, 1, 2, 3], [6, 4, 5, 3])
    sentences = np.array(
        ["lift the cube"] * 10 + ["place the cube on the marker"] * 8,
        dtype=object,
    )
    n = len(episode_index)
    images = np.arange(n, dtype=np.uint8).reshape(n, 1, 1, 1)
    states = np.arange(n * 6, dtype=float).reshape(n, 6) / 10
    actions = states + 0.25
    return episode_index, sentences, images, states, actions


def sampled(tool):
    episode_index, sentences, *_ = synthetic_frames()
    episodes = tool.describe_episodes(episode_index, sentences)
    return tool.sample_frames(episodes, episodes_per_task=2, frames_per_episode=3)


def test_an_oracle_predictor_has_zero_real_error():
    tool = load_tool()
    _, sentences, images, states, actions = synthetic_frames()
    samples = sampled(tool)

    def oracle(image, state, sentence, k, seed):
        del state, sentence, seed
        index = int(image[0, 0, 0])
        return actions[np.minimum(np.arange(index, index + k), len(actions) - 1)]

    result = tool.evaluate_frames(images, states, sentences, actions, samples, oracle, horizon=10, n_action_steps=5)
    assert result["tasks"]["lift"]["real"]["mae"] == 0
    assert result["tasks"]["place"]["real"]["first_mae"] == 0
    assert result["tasks"]["lift"]["real"]["per_joint_mae"] == [0.0] * 6


def test_a_state_holding_predictor_equals_the_hold_baseline():
    tool = load_tool()
    _, sentences, images, states, actions = synthetic_frames()

    def hold(image, state, sentence, k, seed):
        del image, sentence, seed
        return np.repeat(state[None], k, axis=0)

    result = tool.evaluate_frames(images, states, sentences, actions, sampled(tool), hold, 10, 5)
    for task in ("lift", "place"):
        assert result["tasks"][task]["real"]["mae"] == result["tasks"][task]["hold"]["mae"]
        assert result["tasks"][task]["real"]["first_mae"] == result["tasks"][task]["hold"]["first_mae"]


def test_other_image_changes_an_image_reader_but_not_an_image_ignoring_predictor():
    tool = load_tool()
    episode_index, sentences, images, states, _ = synthetic_frames()
    actions = np.repeat(images.reshape(-1, 1).astype(float), 6, axis=1)
    samples = tool.sample_frames(tool.describe_episodes(episode_index, sentences), 2, 3)

    def reads_image(image, state, sentence, k, seed):
        del state, sentence, seed
        return np.full((k, 6), float(image[0, 0, 0]))

    read_result = tool.evaluate_frames(images, states, sentences, actions, samples, reads_image, 1, 1)
    assert read_result["tasks"]["lift"]["real"]["mae"] != read_result["tasks"]["lift"]["other-image"]["mae"]

    def ignores_image(image, state, sentence, k, seed):
        del image, state, sentence, seed
        return np.zeros((k, 6))

    ignored = tool.evaluate_frames(images, states, sentences, actions, samples, ignores_image, 1, 1)
    assert ignored["tasks"]["place"]["real"]["mae"] == ignored["tasks"]["place"]["other-image"]["mae"]


def test_sampling_is_deterministic_spread_out_and_keeps_a_following_action():
    tool = load_tool()
    episode_index = np.repeat(np.arange(10), 5)
    sentences = np.array(["lift"] * 25 + ["marker"] * 25, dtype=object)
    episodes = tool.describe_episodes(episode_index, sentences)
    first = tool.sample_frames(episodes, episodes_per_task=3, frames_per_episode=3)
    second = tool.sample_frames(episodes, episodes_per_task=3, frames_per_episode=3)
    assert first == second
    assert sorted({sample["episode"] for sample in first if sample["task"] == "lift"}) == [0, 2, 4]
    assert sorted({sample["episode"] for sample in first if sample["task"] == "place"}) == [5, 7, 9]
    assert all(sample["index"] <= sample["stop"] - 2 for sample in first)
    assert all(sample["other_episode"] != sample["episode"] for sample in first)


def test_k_is_clipped_at_the_episode_end():
    tool = load_tool()
    _, sentences, images, states, actions = synthetic_frames()
    sample = next(item for item in sampled(tool) if item["index"] == 4)
    seen = []

    def predictor(image, state, sentence, k, seed):
        del image, state, sentence, seed
        seen.append(k)
        return np.zeros((k, 6))

    result = tool.evaluate_frames(images, states, sentences, actions, [sample], predictor, horizon=50, n_action_steps=20)
    assert seen == [2, 2, 2]
    assert result["tasks"]["lift"]["real"]["steps"] == 2


def test_an_episode_that_mixes_task_sentences_is_refused():
    tool = load_tool()
    with pytest.raises(tool.FrameCheckError, match="mixes"):
        tool.describe_episodes(np.array([0, 0]), np.array(["lift", "put it on the marker"], dtype=object))


def run_cli(tmp_path: Path, *arguments: str):
    runs = tmp_path / "runs"
    result = subprocess.run(
        [sys.executable, str(TOOL), *arguments, "--runs-dir", str(runs)],
        check=False,
        capture_output=True,
        text=True,
    )
    return result, runs


def assert_clean_failure(result, runs):
    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout.count("FAIL:") == 1
    assert "Traceback" not in result.stdout + result.stderr
    assert not runs.exists()


def test_a_missing_dataset_fails_without_creating_a_run_folder(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    result, runs = run_cli(tmp_path, "--dataset", str(tmp_path / "missing"), "--checkpoint", f"act={checkpoint}")
    assert_clean_failure(result, runs)


@pytest.mark.parametrize("value", ["act", "=folder", "act="])
def test_a_malformed_checkpoint_value_fails_without_creating_a_run_folder(tmp_path, value):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    result, runs = run_cli(tmp_path, "--dataset", str(dataset), "--checkpoint", value)
    assert_clean_failure(result, runs)


def test_a_duplicate_checkpoint_name_fails_without_creating_a_run_folder(tmp_path):
    dataset = tmp_path / "dataset"
    checkpoint = tmp_path / "checkpoint"
    dataset.mkdir()
    checkpoint.mkdir()
    result, runs = run_cli(
        tmp_path,
        "--dataset",
        str(dataset),
        "--checkpoint",
        f"same={checkpoint}",
        "--checkpoint",
        f"same={checkpoint}",
    )
    assert_clean_failure(result, runs)


def test_a_missing_checkpoint_folder_fails_without_creating_a_run_folder(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    result, runs = run_cli(tmp_path, "--dataset", str(dataset), "--checkpoint", f"act={tmp_path / 'missing'}")
    assert_clean_failure(result, runs)


def test_malformed_checkpoint_json_fails_without_creating_a_run_folder(tmp_path):
    dataset = tmp_path / "dataset"
    checkpoint = tmp_path / "checkpoint"
    dataset.mkdir()
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{bad")
    (checkpoint / "policy_preprocessor.json").write_text("{}")
    result, runs = run_cli(tmp_path, "--dataset", str(dataset), "--checkpoint", f"act={checkpoint}")
    assert_clean_failure(result, runs)


def test_malformed_dataset_json_fails_without_creating_a_run_folder(tmp_path):
    dataset = tmp_path / "dataset"
    checkpoint = tmp_path / "checkpoint"
    (dataset / "meta").mkdir(parents=True)
    checkpoint.mkdir()
    (dataset / "meta" / "info.json").write_text("{bad")
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "policy_preprocessor.json").write_text("{}")
    result, runs = run_cli(tmp_path, "--dataset", str(dataset), "--checkpoint", f"act={checkpoint}")
    assert_clean_failure(result, runs)


def test_importing_the_tool_does_not_import_lerobot_or_rll():
    script = f"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location('frame_check_hygiene', {str(TOOL)!r})
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert not any(name == 'lerobot' or name.startswith('lerobot.') for name in sys.modules)
assert not any(name == 'rll' or name.startswith('rll.') for name in sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_normalized_chw_dataset_images_are_restored_to_hwc_uint8():
    tool = load_tool()

    class Dataset:
        def __getitem__(self, index):
            assert index == 3
            image = np.array([[[0.0, 1.0]], [[0.5, 0.25]], [[128 / 255, 64 / 255]]], dtype=np.float32)
            return {tool.IMAGE_KEY: image}

    image = tool.load_sample_images(Dataset(), {3})[3]
    assert image.dtype == np.uint8
    assert image.shape == (1, 2, 3)
    assert image.tolist() == [[[0, 128, 128], [255, 64, 64]]]


def test_external_model_and_dataset_loaders_are_forced_offline(monkeypatch):
    tool = load_tool()
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(name, "0")
    tool.force_offline()
    assert {name: os.environ[name] for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")} == {
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def test_table_keeps_checkpoint_specific_baselines():
    tool = load_tool()
    _, sentences, images, states, actions = synthetic_frames()

    def zero(image, state, sentence, k, seed):
        del image, state, sentence, seed
        return np.zeros((k, 6))

    samples = sampled(tool)
    one = tool.evaluate_frames(images, states, sentences, actions, samples, zero, 10, 1)
    two = tool.evaluate_frames(images, states, sentences, actions, samples, zero, 10, 2)
    lines = tool.format_table({"one": one, "two": two}).splitlines()
    baseline_lines = [line for line in lines if "data:hold" in line or "data:mean-action" in line]
    assert len(baseline_lines) == 8
    assert any(line.startswith("one") for line in baseline_lines)
    assert any(line.startswith("two") for line in baseline_lines)


def test_help_is_not_reported_as_a_failure(capsys):
    assert load_tool().main(["--help"]) == 0
    assert "FAIL" not in capsys.readouterr().out


def eight_episodes():
    """Episodes 0-3 lift and 100-103 place, five frames each."""
    episode_index = np.repeat([0, 1, 2, 3, 100, 101, 102, 103], 5)
    sentences = np.array(["lift the cube"] * 20 + ["place the cube on the marker"] * 20, dtype=object)
    return episode_index, sentences


def run_with_fake_data(tool, monkeypatch, tmp_path, *extra: str):
    """main() with the LeRobot loaders replaced; the dataset and checkpoint files are real and well formed."""
    dataset = tmp_path / "dataset"
    checkpoint = tmp_path / "checkpoint"
    (dataset / "meta").mkdir(parents=True)
    checkpoint.mkdir()
    features = {key: {} for key in (tool.IMAGE_KEY, tool.STATE_KEY, tool.ACTION_KEY)}
    (dataset / "meta" / "info.json").write_text(json.dumps({"features": features}))
    for filename in ("config.json", "policy_preprocessor.json"):
        (checkpoint / filename).write_text("{}")
    episode_index, sentences = eight_episodes()
    zeros = np.zeros((len(episode_index), 6))
    monkeypatch.setattr(tool, "load_dataset_arrays", lambda folder: (None, episode_index, sentences, zeros, zeros))
    monkeypatch.setattr(
        tool, "load_sample_images",
        lambda data, indices: {index: np.zeros((1, 1, 3), dtype=np.uint8) for index in indices},
    )

    def predictor(image, state, sentence, k, seed):
        return np.zeros((k, 6))

    monkeypatch.setattr(tool, "make_policy_predictor", lambda folder, device: (None, None, predictor, 1))
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(name, "1")
    runs = tmp_path / "runs"
    code = tool.main(
        ["--dataset", str(dataset), "--checkpoint", f"mem={checkpoint}", "--runs-dir", str(runs), *extra]
    )
    return code, runs


def read_sampling(runs: Path) -> dict:
    return json.loads(next(runs.glob("*/result.json")).read_text())["sampling"]


def test_only_listed_episodes_are_sampled_and_used_as_other_images(tmp_path, monkeypatch):
    tool = load_tool()
    code, runs = run_with_fake_data(tool, monkeypatch, tmp_path, "--episodes", "0,1,100,101")
    assert code == 0
    sampling = read_sampling(runs)
    assert sampling["episodes"] == [0, 1, 100, 101]
    assert {sample["episode"] for sample in sampling["samples"]} == {0, 1, 100, 101}
    assert {sample["other_episode"] for sample in sampling["samples"]} == {0, 1, 100, 101}
    assert all(sample["other_index"] // 5 in (0, 1, 4, 5) for sample in sampling["samples"])


def test_without_episodes_the_sampling_is_unchanged(tmp_path, monkeypatch):
    tool = load_tool()
    code, runs = run_with_fake_data(tool, monkeypatch, tmp_path)
    assert code == 0
    sampling = read_sampling(runs)
    assert "episodes" not in sampling
    assert {sample["episode"] for sample in sampling["samples"]} == {0, 1, 2, 3, 100, 101, 102, 103}


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("", "episodes must be"),
        ("0,,1", "episodes must be"),
        ("0,one,100,101", "episodes must be"),
        ("0,1.5,100,101", "episodes must be"),
        ("0,0,1,100,101", "more than once"),
        ("0,1,100,999", "unknown episode 999"),
        ("0,100,101", "at least two"),
        ("0,1,100", "at least two"),
        ("0,1", "at least two"),
    ],
)
def test_a_bad_episode_list_fails_without_creating_a_run_folder(tmp_path, monkeypatch, capsys, value, message):
    tool = load_tool()
    code, runs = run_with_fake_data(tool, monkeypatch, tmp_path, "--episodes", value)
    assert code == 1
    output = capsys.readouterr().out
    assert output.count("FAIL:") == 1 and message in output, output
    assert "PASS" not in output
    assert not runs.exists()


def test_the_record_names_the_episodes_sampled_not_the_ones_listed(tmp_path, monkeypatch):
    tool = load_tool()
    code, runs = run_with_fake_data(
        tool, monkeypatch, tmp_path, "--episodes", "102,101,100,3,2,1,0", "--episodes-per-task", "2"
    )
    assert code == 0
    sampling = read_sampling(runs)
    assert sampling["episodes"] == [0, 3, 100, 102]
    assert sampling["episodes"] == sorted({sample["episode"] for sample in sampling["samples"]})
