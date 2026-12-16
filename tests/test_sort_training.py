"""The training-side tools on the sorting dataset (two cameras, three trays, one sentence per tray)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rll.sort_scene import CAMERAS, TRAYS, sentence_for

ROOT = Path(__file__).resolve().parents[1]
FRONT, WRIST = "observation.images.front", "observation.images.wrist"
# deliberately not grouped by tray: the mapping must come from metadata, never from the episode number
ORDER = ["middle", "right", "left"] * 4
LEFT = [2, 5, 8, 11]
MIDDLE = [0, 3, 6, 9]
RIGHT = [1, 4, 7, 10]


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_sort", ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def tool(name: str, *arguments: str):
    return subprocess.run(
        [sys.executable, str(ROOT / "tools" / f"{name}.py"), *arguments], capture_output=True, text=True, check=False
    )


def assert_fail(result):
    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout.strip().splitlines()[-1].startswith("FAIL:"), result.stdout
    assert "Traceback" not in result.stdout + result.stderr


def sort_info(total: int) -> dict:
    image = {"dtype": "image", "shape": [240, 320, 3], "names": ["height", "width", "channels"]}
    return {
        "total_episodes": total,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [6]},
            "observation.environment_state": {"dtype": "float32", "shape": [7]},
            "action": {"dtype": "float32", "shape": [6]},
            FRONT: dict(image),
            WRIST: {**image, "dtype": "video"},
        },
    }


def sidecar(order) -> dict:
    return {"episodes": [{"episode_index": i, "task": "sort", "sentence": sentence_for(tray)}
                         for i, tray in enumerate(order)]}


def write_episode_table(root: Path, sentences: list[list[str]], indices=None) -> None:
    path = root / "meta/episodes/chunk-000/file-000.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    indices = list(range(len(sentences))) if indices is None else indices
    pq.write_table(pa.table({"episode_index": indices, "tasks": sentences}), path)


def make_sort_dataset(root: Path, order=ORDER) -> Path:
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(sort_info(len(order))))
    (root / "meta/rll_episodes.json").write_text(json.dumps(sidecar(order)))
    write_episode_table(root, [[sentence_for(tray)] for tray in order])
    return root


def option(args: list[str], prefix: str) -> str:
    (found,) = [arg for arg in args if arg.startswith(prefix)]
    return found.split("=", 1)[1]


# ---------------------------------------------------------------- the metadata reader


def test_trays_and_sentences_match_the_scene():
    colab = load("colab_train")
    assert colab.SORT_SENTENCES == {tray: sentence_for(tray) for tray in TRAYS}
    assert colab.SORT_CAMERAS == tuple(f"observation.images.{camera}" for camera in CAMERAS)


def test_tray_of_each_episode_is_read_from_the_metadata_not_the_order(tmp_path):
    colab = load("colab_train")
    assert colab.read_sort_trays(make_sort_dataset(tmp_path / "data")) == {
        "left": LEFT, "middle": MIDDLE, "right": RIGHT,
    }


def _edit_json(path: Path, change) -> None:
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


def _entry(key, value):
    return lambda root: _edit_json(root / "meta/rll_episodes.json", lambda d: d["episodes"][1].__setitem__(key, value))


def _info(change):
    return lambda root: _edit_json(root / "meta/info.json", change)


BROKEN = {
    "no sidecar": lambda root: (root / "meta/rll_episodes.json").unlink(),
    "sidecar not json": lambda root: (root / "meta/rll_episodes.json").write_text("{bad"),
    "sidecar deep": lambda root: (root / "meta/rll_episodes.json").write_text("[" * 100_000 + "]" * 100_000),
    "sidecar a list": lambda root: (root / "meta/rll_episodes.json").write_text("[]"),
    "episodes not a list": lambda root: (root / "meta/rll_episodes.json").write_text('{"episodes": 3}'),
    "null entry": lambda root: _edit_json(root / "meta/rll_episodes.json", lambda d: d["episodes"].__setitem__(1, None)),
    "one entry short": lambda root: _edit_json(root / "meta/rll_episodes.json", lambda d: d["episodes"].pop()),
    "wrong index": _entry("episode_index", 7),
    "boolean index": _entry("episode_index", True),
    "other task": _entry("task", "lift"),
    "unknown sentence": _entry("sentence", "Put the red cube in the left tray."),
    "sentence a list": _entry("sentence", ["left"]),
    "sidecar disagrees with the episode table": _entry("sentence", "Put the green cube in the left tray."),
    "no info": lambda root: (root / "meta/info.json").unlink(),
    "info a list": lambda root: (root / "meta/info.json").write_text("[]"),
    "no features": _info(lambda d: d.pop("features")),
    "no wrist camera": _info(lambda d: d["features"].pop(WRIST)),
    "small front camera": _info(lambda d: d["features"][FRONT].__setitem__("shape", [96, 128, 3])),
    "front camera not images": _info(lambda d: d["features"][FRONT].__setitem__("dtype", "float32")),
    "feature a string": _info(lambda d: d["features"].__setitem__(FRONT, "image")),
    "short action": _info(lambda d: d["features"]["action"].__setitem__("shape", [5])),
    "total episodes text": _info(lambda d: d.__setitem__("total_episodes", "12")),
    "total episodes larger": _info(lambda d: d.__setitem__("total_episodes", 13)),
    "no episode table": lambda root: (root / "meta/episodes/chunk-000/file-000.parquet").unlink(),
    "episode table garbage": lambda root: (root / "meta/episodes/chunk-000/file-000.parquet").write_bytes(b"no"),
    "episode table short": lambda root: write_episode_table(root, [[sentence_for(t)] for t in ORDER[:-1]]),
    "episode table repeats": lambda root: write_episode_table(
        root, [[sentence_for(t)] for t in ORDER], indices=[0, *range(11)]),
    "episode with two sentences": lambda root: write_episode_table(
        root, [[sentence_for(t), sentence_for("left")] for t in ORDER]),
}


@pytest.mark.parametrize("problem", BROKEN)
def test_missing_or_malformed_metadata_is_refused(tmp_path, problem):
    colab = load("colab_train")
    root = make_sort_dataset(tmp_path / "data")
    BROKEN[problem](root)
    with pytest.raises(colab.SortDataError):
        colab.read_sort_trays(root)


# ---------------------------------------------------------------- ACT on one tray


def test_one_tray_act_command_takes_that_trays_episodes_and_both_cameras(tmp_path):
    colab = load("colab_train")
    data = make_sort_dataset(tmp_path / "data")
    args = colab.build_command("sort-left", 3, data, tmp_path / "out")
    assert option(args, "--dataset.episodes=") == "[2,5,8]"
    assert option(args, "--dataset.repo_id=") == "local/s1_sort_images"
    assert option(args, "--policy.type=") == "act"
    inputs = json.loads(option(args, "--policy.input_features="))
    assert inputs == {
        "observation.state": {"type": "STATE", "shape": [6]},
        FRONT: {"type": "VISUAL", "shape": [3, 240, 320]},
        WRIST: {"type": "VISUAL", "shape": [3, 240, 320]},
    }
    assert "environment_state" not in " ".join(args)
    assert option(args, "--output_dir=") == str(tmp_path / "out" / "sort-left_act_3-train")


def test_one_tray_act_run_records_the_episodes_it_used(tmp_path):
    colab = load("colab_train")
    data = make_sort_dataset(tmp_path / "data")
    out = tmp_path / "out"
    out.mkdir()
    fake = tmp_path / "fake.py"
    fake.write_text("print('step:3 loss:0.8 step_s:0.1 mem_gb:3.0')\n")
    assert colab.run_training("sort-right", 2, data, out, steps=3, trainer=[sys.executable, str(fake)]) == 0
    row = json.loads((out / "sort-right_act_2.json").read_text())
    assert row["task"] == "sort-right"
    assert row["episodes"] == RIGHT[:2]


@pytest.mark.parametrize("case", ["too many demos", "no sidecar"])
def test_one_tray_act_run_fails_before_writing_anything(tmp_path, case):
    data = make_sort_dataset(tmp_path / "data")
    if case == "no sidecar":
        (data / "meta/rll_episodes.json").unlink()
    out = tmp_path / "out"
    out.mkdir()
    demos = "5" if case == "too many demos" else "2"
    assert_fail(tool("colab_train", "run", "--task", "sort-left", "--demos", demos, "--data", str(data),
                     "--out", str(out)))
    assert list(out.iterdir()) == []


# ---------------------------------------------------------------- SmolVLA

SMOLVLA_RENAME = {FRONT: "observation.images.camera1", WRIST: "observation.images.camera2"}
SMOLVLA_INPUTS = {"observation.state", "observation.images.camera1", "observation.images.camera2"}
SAVED_INPUTS = SMOLVLA_INPUTS | {"observation.images.camera3"}  # what a real checkpoint declares


def hundred_per_tray(tmp_path: Path) -> Path:
    return make_sort_dataset(tmp_path / "data", ["right", "left", "middle"] * 100)


def test_smolvla_sort_command_trains_the_action_expert_on_both_cameras(tmp_path):
    kaggle = load("kaggle_smolvla")
    data = hundred_per_tray(tmp_path)
    args = kaggle.build_command("sort_frozen_100", data, tmp_path / "out")
    assert option(args, "--dataset.repo_id=") == "local/s1_sort_images"
    assert option(args, "--policy.path=") == "lerobot/smolvla_base"
    assert json.loads(option(args, "--rename_map=")) == SMOLVLA_RENAME
    assert option(args, "--policy.empty_cameras=") == "0"
    assert set(json.loads(option(args, "--policy.input_features="))) == SMOLVLA_INPUTS
    assert json.loads(option(args, "--dataset.episodes=")) == list(range(300))
    assert option(args, "--batch_size=") == "8"
    assert not [a for a in args if a.startswith(("--policy.freeze", "--policy.train_expert", "--policy.use_peft",
                                                 "--peft."))]
    assert "environment_state" not in " ".join(args)


def test_memorize_run_takes_two_demos_of_each_tray(tmp_path):
    kaggle = load("kaggle_smolvla")
    data = make_sort_dataset(tmp_path / "data")
    args = kaggle.build_command("sort_memorize_2", data, tmp_path / "out")
    assert json.loads(option(args, "--dataset.episodes=")) == [0, 1, 2, 3, 4, 5]
    shuffled = make_sort_dataset(tmp_path / "other", ["left", "left", "left", "middle", "middle", "right", "right"])
    args = kaggle.build_command("sort_memorize_2", shuffled, tmp_path / "out")
    assert json.loads(option(args, "--dataset.episodes=")) == [0, 1, 3, 4, 5, 6]


def run_smolvla(kaggle, name, data, out, tmp_path, **options):
    fake = tmp_path / "fake.py"
    fake.write_text("print('step:3 loss:0.8 step_s:0.1 mem_gb:3.0')\n")
    out.mkdir()
    code = kaggle.run_training(name, data, out, steps=3, trainer=[sys.executable, str(fake)], **options)
    return code, json.loads((out / f"{name}.json").read_text())


def test_smolvla_sort_row_records_demos_per_tray(tmp_path):
    kaggle = load("kaggle_smolvla")
    data = make_sort_dataset(tmp_path / "data")
    code, row = run_smolvla(kaggle, "sort_memorize_2", data, tmp_path / "out", tmp_path)
    assert code == 0
    assert (row["demos_per_task"], row["episodes"]) == (2, [0, 1, 2, 3, 4, 5])
    _, chosen = run_smolvla(kaggle, "sort_memorize_2", data, tmp_path / "out2", tmp_path, episodes=[2, 5])
    assert (chosen["demos_per_task"], chosen["episodes"]) == (None, [2, 5])


def test_speed_mode_uses_the_sort_episodes(tmp_path):
    kaggle = load("kaggle_smolvla")
    data = make_sort_dataset(tmp_path / "data")
    out = tmp_path / "out"
    out.mkdir()
    fake = tmp_path / "fake.py"
    fake.write_text("print('step:5 loss:1 step_s:1 mem_gb:1')\nprint('Training: 5/5 [done]')\n")
    assert kaggle.run_speed("sort_memorize_2", data, out, batches=[8], steps=5, hours=1,
                            trainer=[sys.executable, str(fake)]) == 0
    command = json.loads((out / "speed.json").read_text())["batches"][0]["command"]
    assert "--dataset.episodes=[0,1,2,3,4,5]" in command


@pytest.mark.parametrize("extra", [["--name", "sort_frozen_100"], ["--name", "sort_memorize_2", "--episodes", "0,12"]])
def test_smolvla_refuses_too_few_demos_or_an_unknown_episode(tmp_path, extra):
    data = make_sort_dataset(tmp_path / "data")
    out = tmp_path / "out"
    out.mkdir()
    assert_fail(tool("kaggle_smolvla", "run", *extra, "--data", str(data), "--out", str(out)))
    assert list(out.iterdir()) == []


@pytest.mark.parametrize("mode", ["run", "speed"])
def test_smolvla_sort_without_metadata_fails(tmp_path, mode):
    data = make_sort_dataset(tmp_path / "data")
    (data / "meta/rll_episodes.json").write_text("{bad")
    out = tmp_path / "out"
    out.mkdir()
    assert_fail(tool("kaggle_smolvla", mode, "--name", "sort_memorize_2", "--data", str(data), "--out", str(out)))


def test_sort_bundle_holds_the_dataset_and_the_tools(tmp_path):
    export = tmp_path / "export"
    make_sort_dataset(export / "dataset")
    (export / "run.json").write_text('{"passed": true}')
    out = tmp_path / "bundle.zip"
    result = tool("kaggle_smolvla", "bundle", "--sort-export", str(export), "--out", str(out))
    assert result.returncode == 0, result.stdout + result.stderr
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
    assert {"export.json", "dataset/meta/rll_episodes.json", "dataset/meta/episodes/chunk-000/file-000.parquet",
            "tools/kaggle_smolvla.py", "tools/colab_train.py", "tools/frame_check.py", "tools/learning_bar.py",
            "tools/smolvla_summary.py", "tools/lerobot_policy_server.py", "src/rll/run_folder.py",
            "src/rll/policy_wire.py"} <= names


@pytest.mark.parametrize("problem", ["no sidecar", "bad run.json"])
def test_sort_bundle_refuses_a_broken_export_before_creating_the_zip(tmp_path, problem):
    export = tmp_path / "export"
    make_sort_dataset(export / "dataset")
    (export / "run.json").write_text("{}" if problem == "no sidecar" else "[")
    if problem == "no sidecar":
        (export / "dataset/meta/rll_episodes.json").unlink()
    out = tmp_path / "bundle.zip"
    assert_fail(tool("kaggle_smolvla", "bundle", "--sort-export", str(export), "--out", str(out)))
    assert not out.exists()


# ---------------------------------------------------------------- frame check


def frame_arrays():
    """The twelve episodes of ORDER, five frames each; the front image carries the frame number."""
    episode_index = np.repeat(np.arange(len(ORDER)), 5)
    sentences = np.array([sentence_for(ORDER[e]) for e in episode_index], dtype=object)
    states = np.zeros((len(episode_index), 6))
    return episode_index, sentences, states, states + 1.0


def test_frame_check_groups_by_tray_and_swaps_in_another_trays_sentence():
    frame = load("frame_check")
    episode_index, sentences, states, actions = frame_arrays()
    episodes = frame.describe_episodes(episode_index, sentences, frame.TRAYS)
    assert [e["task"] for e in episodes] == ORDER
    samples = frame.sample_frames(episodes, 10, 5, groups=frame.TRAYS)
    assert {s["task"] for s in samples} == set(TRAYS)
    assert all(ORDER[s["episode"]] == ORDER[s["other_episode"]] == s["task"] for s in samples)

    heard = {}

    def left_only(image, state, sentence, k, seed):
        del seed
        heard.setdefault(ORDER[int(image)], set()).add(sentence)
        return np.ones((k, 6)) if sentence == sentence_for("left") else np.repeat(state[None], k, axis=0)

    images = {i: int(episode_index[i]) for i in range(len(episode_index))}
    result = frame.evaluate_frames(images, states, sentences, actions, samples, left_only, 50, 50, frame.TRAYS)
    assert result["tasks"]["left"]["real"]["hold_ratio"] == 0
    assert result["tasks"]["middle"]["real"]["hold_ratio"] == 1
    left, middle, right = (sentence_for(tray) for tray in TRAYS)
    assert heard == {"left": {left, middle}, "middle": {middle, right}, "right": {right, left}}
    assert "right" in frame.format_table({"a": result}, frame.TRAYS)


def sort_checkpoint(folder: Path, inputs=(FRONT, WRIST), rename=None) -> Path:
    folder.mkdir(parents=True)
    features = {"observation.state": {"type": "STATE"}, **{key: {"type": "VISUAL"} for key in inputs}}
    (folder / "config.json").write_text(json.dumps({"input_features": features}))
    step = {"registry_name": "rename_observations_processor", "config": {"rename_map": rename or {}}}
    (folder / "policy_preprocessor.json").write_text(json.dumps({"steps": [step]}))
    return folder


def run_frame(frame, monkeypatch, tmp_path, *extra, predict=None, checkpoint=None, data=None, loaded=None):
    data = make_sort_dataset(tmp_path / "data") if data is None else data
    checkpoint = sort_checkpoint(tmp_path / "checkpoint") if checkpoint is None else checkpoint
    episode_index, sentences, states, actions = frame_arrays()
    sentences = sentences if loaded is None else loaded
    monkeypatch.setattr(frame, "load_dataset_arrays",
                        lambda folder: (None, episode_index, sentences, states, actions))
    monkeypatch.setattr(frame, "load_sample_images", lambda dataset, indices, keys=None: {i: i for i in indices})

    def perfect_left(image, state, sentence, k, seed):
        del image, seed
        return np.ones((k, 6)) if sentence == sentence_for("left") else np.repeat(state[None], k, axis=0)

    class Torch:
        pass

    monkeypatch.setattr(frame, "make_policy_predictor",
                        lambda folder, device, cameras=None: (Torch(), None, predict or perfect_left, 50))
    runs = tmp_path / "runs"
    code = frame.main(["--dataset", str(data), "--checkpoint", f"s1={checkpoint}", "--runs-dir", str(runs), *extra])
    return code, runs


def test_frame_check_applies_the_learning_bar_to_each_tray(tmp_path, monkeypatch, capsys):
    frame = load("frame_check")
    code, runs = run_frame(frame, monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert code == 0, out
    (line,) = [line for line in out.splitlines() if line.startswith("LEARNING BAR")]
    assert "NOT MET" in line and "left=0.000" in line and "middle=1.000" in line and "right=1.000" in line
    record = json.loads(next(runs.glob("*/result.json")).read_text())
    assert record["learning_bar"]["s1"] == {"ratios": {"left": 0.0, "middle": 1.0, "right": 1.0}, "met": False, "bar": 0.5}
    assert record["cameras"] == [FRONT, WRIST]


def test_frame_check_bar_is_met_only_when_every_checked_tray_is_below_half(tmp_path, monkeypatch, capsys):
    frame = load("frame_check")

    def perfect(image, state, sentence, k, seed):
        return np.ones((k, 6))

    code, _ = run_frame(frame, monkeypatch, tmp_path, predict=perfect)
    out = capsys.readouterr().out
    assert code == 0, out
    assert "LEARNING BAR MET s1" in out and "NOT MET" not in out


def test_frame_check_can_judge_a_one_tray_policy_and_says_so(tmp_path, monkeypatch, capsys):
    frame = load("frame_check")
    code, runs = run_frame(frame, monkeypatch, tmp_path, "--trays", "left")
    out = capsys.readouterr().out
    assert code == 0, out
    assert "LEARNING BAR MET s1" in out and "trays checked: left only" in out
    record = json.loads(next(runs.glob("*/result.json")).read_text())
    assert list(record["results"]["s1"]["tasks"]) == ["left"]


def test_frame_check_gives_no_verdict_when_a_ratio_is_missing(tmp_path, monkeypatch, capsys):
    frame = load("frame_check")
    data = make_sort_dataset(tmp_path / "data")
    episode_index, sentences, states, _ = frame_arrays()
    checkpoint = sort_checkpoint(tmp_path / "checkpoint")
    monkeypatch.setattr(frame, "load_dataset_arrays",
                        lambda folder: (None, episode_index, sentences, states, states))  # holding still is exact
    monkeypatch.setattr(frame, "load_sample_images", lambda dataset, indices, keys=None: {i: i for i in indices})
    monkeypatch.setattr(frame, "make_policy_predictor", lambda folder, device, cameras=None: (
        None, None, lambda image, state, sentence, k, seed: np.ones((k, 6)), 50))
    code = frame.main(["--dataset", str(data), "--checkpoint", f"s1={checkpoint}", "--runs-dir", str(tmp_path / "r")])
    out = capsys.readouterr().out
    assert code == 1
    assert "FRAME CHECK FAILED, no verdict" in out and "BAR MET" not in out


@pytest.mark.parametrize("problem", ["no sidecar", "env state input", "one camera", "swapped to nowhere",
                                     "unknown tray", "bad input_features"])
def test_frame_check_refuses_before_making_a_run_folder(tmp_path, monkeypatch, capsys, problem):
    frame = load("frame_check")
    data = make_sort_dataset(tmp_path / "data")
    checkpoint, extra = None, []
    if problem == "no sidecar":
        (data / "meta/rll_episodes.json").unlink()
    if problem == "env state input":
        checkpoint = sort_checkpoint(tmp_path / "c", (FRONT, WRIST, "observation.environment_state"))
    if problem == "one camera":
        checkpoint = sort_checkpoint(tmp_path / "c", (FRONT,))
    if problem == "swapped to nowhere":
        checkpoint = sort_checkpoint(tmp_path / "c", ("observation.images.camera1", "observation.images.camera2"))
    if problem == "unknown tray":
        extra = ["--trays", "top"]
    if problem == "bad input_features":
        checkpoint = sort_checkpoint(tmp_path / "c")
        (checkpoint / "config.json").write_text('{"input_features": []}')
    code, runs = run_frame(frame, monkeypatch, tmp_path, *extra, data=data, checkpoint=checkpoint)
    out = capsys.readouterr().out
    assert code == 1 and out.count("FAIL:") == 1, out
    assert not runs.exists()


def test_frame_check_accepts_a_renamed_smolvla_checkpoint(tmp_path, monkeypatch, capsys):
    frame = load("frame_check")
    checkpoint = sort_checkpoint(
        tmp_path / "c", ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3"),
        SMOLVLA_RENAME)
    code, _ = run_frame(frame, monkeypatch, tmp_path, checkpoint=checkpoint)
    assert code == 0, capsys.readouterr().out


def test_frame_check_fails_when_the_frames_disagree_with_the_metadata(tmp_path, monkeypatch, capsys):
    frame = load("frame_check")
    _, sentences, _, _ = frame_arrays()
    sentences[:5] = sentence_for("left")  # episode 0 is a middle-tray episode in the metadata
    code, _ = run_frame(frame, monkeypatch, tmp_path, loaded=sentences)
    out = capsys.readouterr().out
    assert code == 1 and "FAIL:" in out and "episode 0" in out


def test_frame_check_loads_both_cameras_of_a_frame():
    frame = load("frame_check")
    item = {FRONT: np.zeros((3, 2, 4), dtype=np.uint8), WRIST: np.full((3, 2, 4), 7, dtype=np.uint8)}
    images = frame.load_sample_images([item], {0}, (FRONT, WRIST))
    assert [images[0][key].shape for key in (FRONT, WRIST)] == [(2, 4, 3)] * 2
    assert images[0][WRIST].max() == 7
    with pytest.raises(frame.FrameCheckError):
        frame.load_sample_images([{FRONT: item[FRONT]}], {0}, (FRONT, WRIST))


def test_the_predictor_feeds_both_cameras_and_never_the_cube_pose(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    frame = load("frame_check")
    seen = {}

    class Policy:
        config = types.SimpleNamespace(n_action_steps=4)

        def reset(self):
            pass

        def select_action(self, batch):
            seen.update(batch)
            return torch.zeros(6)

    server = types.SimpleNamespace(
        load=lambda checkpoint, camera_key, device: (torch, Policy(), dict, lambda a: a, camera_key,
                                                     "observation.state"),
        fp32_expert_from_env=lambda environ: False)
    monkeypatch.setattr(frame, "_load_path_module", lambda name, path: server)
    _, _, predict, steps = frame.make_policy_predictor(tmp_path, "cpu", (FRONT, WRIST))
    image = {FRONT: np.zeros((2, 4, 3), dtype=np.uint8), WRIST: np.full((2, 4, 3), 255, dtype=np.uint8)}
    assert predict(image, np.zeros(6), sentence_for("left"), 1, 0).shape == (1, 6)
    assert steps == 4
    assert set(seen) == {"observation.state", FRONT, WRIST, "task"}
    assert float(seen[FRONT].max()) == 0 and float(seen[WRIST].min()) == 1
    assert tuple(seen[WRIST].shape) == (3, 2, 4)


def test_the_predictor_applies_the_fp32_expert_flag_once_before_load(tmp_path, monkeypatch):
    frame = load("frame_check")
    calls = []

    def fp32(environ):
        calls.append(("fp32", environ.get("LEROBOT_FP32_EXPERT")))
        return True

    def fake_load(checkpoint, camera_key, device):
        calls.append(("load",))
        raise RuntimeError("stop after load")

    server = types.SimpleNamespace(load=fake_load, fp32_expert_from_env=fp32)
    monkeypatch.setattr(frame, "_load_path_module", lambda name, path: server)
    monkeypatch.setenv("LEROBOT_FP32_EXPERT", "1")
    with pytest.raises(RuntimeError, match="stop after load"):
        frame.make_policy_predictor(tmp_path, "cpu", (FRONT, WRIST))
    assert calls == [("fp32", "1"), ("load",)]


# ---------------------------------------------------------------- returned run folders

LOG = ("num_learnable_params=100 (100)\nnum_total_params=1000 (1K)\n"
       "Training: 100%|##########| 20/20 [01:00<00:00]\nstep:20 loss:0.2 step_s:0.1 mem_gb:1.0\n")


def act_run(tmp_path: Path, episodes=(2, 5, 8), inputs=("observation.state", FRONT, WRIST), saved_episodes=None) -> Path:
    run = tmp_path / "act"
    stem = "sort-left_act_3"
    checkpoint = run / f"{stem}-train/checkpoints/000020/pretrained_model"
    checkpoint.mkdir(parents=True)
    episodes = list(episodes)
    row = {"task": "sort-left", "policy": "act", "demos": 3, "episodes": episodes, "steps_requested": 20,
           "steps_done": 20, "batch_size": 8, "seed": 0, "exit": 0, "step_s": 0.1, "peak_vram_gb": 1.0,
           "final_loss": 0.2, "seconds": 1.0, "checkpoint": f"{stem}-train/checkpoints/000020/pretrained_model",
           "command": ["--policy.type=act", "--policy.push_to_hub=false", "--dataset.repo_id=local/s1_sort_images",
                       f"--dataset.episodes=[{','.join(map(str, episodes))}]", "--steps=20", "--batch_size=8",
                       "--seed=0"]}
    (run / f"{stem}.json").write_text(json.dumps(row))
    (run / f"{stem}.log").write_text(LOG)
    (checkpoint / "config.json").write_text(json.dumps({"input_features": {key: {} for key in inputs}}))
    with (checkpoint / "model.safetensors").open("wb") as model:
        model.truncate(1_000_001)
    (checkpoint / "train_config.json").write_text(json.dumps({
        "dataset": {"episodes": saved_episodes or episodes}, "seed": 0, "batch_size": 8, "steps": 20}))
    return run


def act_summary(run, data=None):
    extra = [] if data is None else ["--data", str(data)]
    return tool("train_summary", str(run), "--expect", "sort-left:3", *extra)


def test_act_sort_run_passes_with_its_dataset(tmp_path):
    result = act_summary(act_run(tmp_path), make_sort_dataset(tmp_path / "data"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "sort-left " in result.stdout and "PASS" in result.stdout


@pytest.mark.parametrize("change", [
    {"episodes": (0, 1, 2)},                                              # the first three episodes, not the left ones
    {"saved_episodes": [0, 1, 2]},
    {"inputs": ("observation.state", FRONT)},
    {"inputs": ("observation.state", FRONT, WRIST, "observation.environment_state")},
    {"inputs": ("observation.state", "observation.images.policy")},
])
def test_act_sort_run_with_wrong_episodes_or_inputs_fails(tmp_path, change):
    result = act_summary(act_run(tmp_path, **change), make_sort_dataset(tmp_path / "data"))
    assert result.returncode == 1 and "FAIL:" in result.stdout, result.stdout
    assert "Traceback" not in result.stdout + result.stderr


@pytest.mark.parametrize("problem", ["no --data", "broken metadata"])
def test_act_sort_run_cannot_pass_without_readable_metadata(tmp_path, problem):
    data = make_sort_dataset(tmp_path / "data")
    (data / "meta/rll_episodes.json").write_text("null")
    assert_fail(act_summary(act_run(tmp_path), None if problem == "no --data" else data))


def vla_run(tmp_path: Path, episodes=(0, 1, 2, 3, 4, 5), inputs=SAVED_INPUTS, rename=SMOLVLA_RENAME,
            saved_episodes=None, demos=2) -> Path:
    run = tmp_path / "vla"
    name = "sort_memorize_2"
    checkpoint = run / f"{name}-train/checkpoints/000020/pretrained_model"
    checkpoint.mkdir(parents=True)
    episodes = list(episodes)
    row = {"name": name, "demos_per_task": demos, "episodes": episodes, "config": "frozen", "steps_requested": 20,
           "steps_done": 20, "final_loss": 0.2, "step_s": 0.1, "peak_vram_gb": 1.0, "learnable_params": 100,
           "total_params": 1000, "batch_size": 8, "seed": 0, "exit": 0, "seconds": 1.0, "command": ["x"],
           "checkpoint": f"{name}-train/checkpoints/000020/pretrained_model"}
    (run / f"{name}.json").write_text(json.dumps(row))
    (run / f"{name}.log").write_text(LOG)
    (checkpoint / "config.json").write_text(json.dumps({"input_features": {key: {} for key in inputs}}))
    step = {"registry_name": "rename_observations_processor", "config": {"rename_map": rename}}
    (checkpoint / "policy_preprocessor.json").write_text(json.dumps({"steps": [step]}))
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    saved = {"dataset": {"episodes": saved_episodes or episodes}}
    (checkpoint / "train_config.json").write_text(json.dumps(saved))
    return run


def vla_summary(run, data=None):
    extra = [] if data is None else ["--data", str(data)]
    return tool("smolvla_summary", str(run), "--expect", "sort_memorize_2", *extra)


def test_smolvla_sort_run_passes_with_its_dataset(tmp_path):
    result = vla_summary(vla_run(tmp_path), make_sort_dataset(tmp_path / "data"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "sort_memorize_2" in result.stdout and "PASS" in result.stdout


@pytest.mark.parametrize("change", [
    {"episodes": (0, 1, 2, 3, 4, 6)},
    {"saved_episodes": [0, 1]},
    {"demos": 100},
    {"inputs": SAVED_INPUTS | {"observation.environment_state"}},
    {"inputs": SAVED_INPUTS | {"observation.images.empty_camera_0"}},
    {"inputs": SAVED_INPUTS - {"observation.images.camera2"}},
    {"rename": {FRONT: "observation.images.camera2", WRIST: "observation.images.camera1"}},
    {"rename": {"observation.images.policy": "observation.images.camera1"}},
])
def test_smolvla_sort_run_with_wrong_episodes_cameras_or_inputs_fails(tmp_path, change):
    result = vla_summary(vla_run(tmp_path, **change), make_sort_dataset(tmp_path / "data"))
    assert result.returncode == 1 and "FAIL:" in result.stdout, result.stdout
    assert "Traceback" not in result.stdout + result.stderr


@pytest.mark.parametrize("problem", ["no --data", "broken metadata", "no train_config"])
def test_smolvla_sort_run_cannot_pass_without_its_independent_sources(tmp_path, problem):
    data = make_sort_dataset(tmp_path / "data")
    run = vla_run(tmp_path)
    if problem == "broken metadata":
        (data / "meta/rll_episodes.json").write_text("{}")
    if problem == "no train_config":
        next(run.rglob("train_config.json")).write_text('{"dataset": null}')
    result = vla_summary(run, None if problem == "no --data" else data)
    assert_fail(result)


def test_frame_check_can_apply_the_stricter_memorize_bar_and_records_it(tmp_path, monkeypatch, capsys):
    frame = load("frame_check")
    code, runs = run_frame(frame, monkeypatch, tmp_path, "--trays", "left", "--bar", "0.2")
    out = capsys.readouterr().out
    assert code == 0, out
    assert "real/hold < 0.2 on each tray" in out and "LEARNING BAR MET s1" in out
    record = json.loads(next(runs.glob("*/result.json")).read_text())
    assert record["learning_bar"]["s1"]["bar"] == 0.2


def test_frame_check_without_a_bar_option_keeps_half_and_records_it(tmp_path, monkeypatch, capsys):
    frame = load("frame_check")
    code, runs = run_frame(frame, monkeypatch, tmp_path, "--trays", "left")
    assert code == 0, capsys.readouterr().out
    assert json.loads(next(runs.glob("*/result.json")).read_text())["learning_bar"]["s1"]["bar"] == 0.5


@pytest.mark.parametrize("value", ["0", "-0.1", "1.5", "nan", "inf", "abc"])
def test_frame_check_refuses_a_bar_outside_zero_to_one(tmp_path, monkeypatch, capsys, value):
    frame = load("frame_check")
    code, runs = run_frame(frame, monkeypatch, tmp_path, "--trays", "left", "--bar", value)
    assert code == 1 and capsys.readouterr().out.lstrip().startswith("FAIL") and not runs.exists()
