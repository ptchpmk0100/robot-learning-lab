"""Compare LeRobot policies with recorded actions on deterministic training frames.

Run in the repository's LeRobot environment, for example:

    env -u PYTHONPATH uv run --project tools/lerobot_check python tools/frame_check.py \
        --dataset runs/EXPORT/dataset --checkpoint smolvla=runs/TRAIN/checkpoints/002000/pretrained_model

On a sorting dataset (front and wrist cameras) both cameras are fed, the numbers are reported per tray, and the learning bar
(docs/BARS.md bar 6) is applied to each tray. `--trays left` judges a policy trained on one tray only.

Torch and LeRobot are imported only while loading local data or a policy.  The sampling and metric functions use plain
NumPy arrays so the repository's main environment can test this module without importing LeRobot.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

IMAGE_KEY = "observation.images.policy"
STATE_KEY = "observation.state"
ACTION_KEY = "action"
TASKS = ("lift", "place")
TRAYS = ("left", "middle", "right")
SORT_CAMERAS = ("observation.images.front", "observation.images.wrist")
TRAY_SENTENCES = {f"Put the green cube in the {tray} tray.": tray for tray in TRAYS}


class FrameCheckError(Exception):
    """An input cannot produce a trustworthy frame check."""


class FailParser(argparse.ArgumentParser):
    def error(self, message):
        raise FrameCheckError(message)


def _task(sentence) -> str:
    if not isinstance(sentence, str) or not sentence.strip():
        raise FrameCheckError(f"task sentence must be non-empty text, got {sentence!r}")
    return "place" if "marker" in sentence.lower() else "lift"


def _tray(sentence) -> str:
    if not isinstance(sentence, str) or sentence not in TRAY_SENTENCES:
        raise FrameCheckError(f"not a sorting sentence: {sentence!r}")
    return TRAY_SENTENCES[sentence]


def _label_of(groups) -> Callable:
    """How a sentence names its group: a tray of the sorting task, or lift and place."""
    return _tray if set(groups) <= set(TRAYS) else _task


def describe_episodes(episode_indices, sentences, groups=TASKS) -> list[dict]:
    """Describe contiguous episodes and refuse an episode whose sentences imply both tasks."""
    label = _label_of(groups)
    episode_indices = np.asarray(episode_indices)
    sentences = np.asarray(sentences, dtype=object)
    if episode_indices.ndim != 1 or sentences.ndim != 1 or len(episode_indices) != len(sentences):
        raise FrameCheckError("episode indices and sentences must be equally sized one-dimensional arrays")
    if len(episode_indices) == 0:
        raise FrameCheckError("the dataset has no frames")
    episodes = []
    seen = set()
    start = 0
    while start < len(episode_indices):
        episode = int(episode_indices[start])
        stop = start + 1
        while stop < len(episode_indices) and int(episode_indices[stop]) == episode:
            stop += 1
        if episode in seen:
            raise FrameCheckError(f"episode {episode} is not stored contiguously")
        seen.add(episode)
        tasks = {label(sentence) for sentence in sentences[start:stop]}
        if len(tasks) != 1:
            raise FrameCheckError(f"episode {episode} mixes {' and '.join(sorted(tasks))} task sentences")
        if stop - start < 2:
            raise FrameCheckError(f"episode {episode} has no frame with a following action")
        episodes.append({"episode": episode, "start": start, "stop": stop, "task": tasks.pop()})
        start = stop
    return episodes


def _spread(items: list, count: int) -> list:
    count = min(count, len(items))
    if count == 0:
        return []
    positions = np.rint(np.linspace(0, len(items) - 1, count)).astype(int)
    return [items[int(position)] for position in positions]


def parse_episodes(value: str) -> list[int]:
    items = value.split(",")
    if not all(re.fullmatch(r"[0-9]{1,6}", item) for item in items):
        raise FrameCheckError("episodes must be comma-separated episode numbers, for example 0,1,100,101")
    listed = [int(item) for item in items]
    if len(set(listed)) != len(listed):
        raise FrameCheckError("episodes lists an episode more than once")
    return listed


def sample_frames(
    episodes: list[dict], episodes_per_task: int, frames_per_episode: int, only: list[int] | None = None,
    groups=TASKS,
) -> list[dict]:
    """Select evenly spread episodes and eligible frames, with deterministic counterfactual-image partners."""
    if episodes_per_task < 1 or frames_per_episode < 1:
        raise FrameCheckError("episodes-per-task and frames-per-episode must be positive")
    if only is not None:
        stored = {episode["episode"] for episode in episodes}
        unknown = next((number for number in only if number not in stored), None)
        if unknown is not None:
            raise FrameCheckError(f"unknown episode {unknown}: the dataset does not have it")
        episodes = [episode for episode in episodes if episode["episode"] in only]
    selected = {}
    for task in groups:
        candidates = [episode for episode in episodes if episode["task"] == task]
        selected[task] = _spread(candidates, episodes_per_task)
        if len(selected[task]) < 2:
            raise FrameCheckError(f"task {task!r} needs at least two sampled episodes for other-image")

    samples = []
    for task in groups:
        task_episodes = selected[task]
        for episode_position, episode in enumerate(task_episodes):
            partner = task_episodes[(episode_position + 1) % len(task_episodes)]
            eligible = episode["stop"] - episode["start"] - 1
            offsets = np.rint(np.linspace(0, eligible - 1, min(frames_per_episode, eligible))).astype(int)
            partner_eligible = partner["stop"] - partner["start"] - 1
            for offset in offsets:
                fraction = 0.0 if eligible == 1 else float(offset) / (eligible - 1)
                partner_offset = round(fraction * (partner_eligible - 1))
                samples.append(
                    {
                        "task": task,
                        "episode": episode["episode"],
                        "index": episode["start"] + int(offset),
                        "stop": episode["stop"],
                        "other_episode": partner["episode"],
                        "other_index": partner["start"] + partner_offset,
                    }
                )
    return samples


def task_mean_actions(actions, sentences, groups=TASKS) -> dict[str, np.ndarray]:
    actions = np.asarray(actions, dtype=float)
    sentences = np.asarray(sentences, dtype=object)
    if actions.ndim != 2 or actions.shape[1] != 6 or len(actions) != len(sentences):
        raise FrameCheckError("actions must be [frames, 6] and have one task sentence per frame")
    label = _label_of(groups)
    tasks = np.array([label(sentence) for sentence in sentences], dtype=object)
    means = {}
    for task in groups:
        mask = tasks == task
        if not np.any(mask):
            raise FrameCheckError(f"the dataset has no {task} actions")
        means[task] = actions[mask].mean(axis=0)
    return means


def _metrics(step_errors: list[np.ndarray], first_errors: list[np.ndarray], frames: int) -> dict:
    steps = np.concatenate(step_errors, axis=0)
    first = np.stack(first_errors)
    return {
        "mae": float(steps.mean()),
        "first_mae": float(first.mean()),
        "per_joint_mae": [float(value) for value in steps.mean(axis=0)],
        "frames": int(frames),
        "steps": len(steps),
    }


def evaluate_frames(
    images,
    states,
    sentences,
    actions,
    samples: list[dict],
    predict: Callable,
    horizon: int,
    n_action_steps: int,
    groups=TASKS,
) -> dict:
    """Evaluate three policy conditions and two data-only baselines over sampled chunks."""
    states = np.asarray(states, dtype=float)
    sentences = np.asarray(sentences, dtype=object)
    actions = np.asarray(actions, dtype=float)
    if states.ndim != 2 or states.shape[1] != 6 or actions.shape != states.shape:
        raise FrameCheckError("state and action arrays must both have shape [frames, 6]")
    if len(sentences) != len(actions) or horizon < 1 or n_action_steps < 1:
        raise FrameCheckError("sentences must match the frames and horizons must be positive")
    means = task_mean_actions(actions, sentences, groups)
    if _label_of(groups) is _tray:
        # the next tray's sentence, whether or not that tray is being judged
        sentence_of = {tray: sentence for sentence, tray in TRAY_SENTENCES.items()}
        other_sentences = {tray: sentence_of[TRAYS[(TRAYS.index(tray) + 1) % len(TRAYS)]] for tray in groups}
    else:
        other_sentences = {
            "lift": next(sentence for sentence in sentences if _task(sentence) == "place"),
            "place": next(sentence for sentence in sentences if _task(sentence) == "lift"),
        }
    names = ("real", "other-image", "other-sentence", "hold", "mean-action")
    errors = {
        task: {name: {"steps": [], "first": [], "frames": 0} for name in names}
        for task in groups
    }

    for sample in samples:
        task = sample["task"]
        index = int(sample["index"])
        k = min(horizon, n_action_steps, int(sample["stop"]) - index)
        if k < 1 or index + k > len(actions):
            raise FrameCheckError(f"sample at frame {index} runs outside its episode")
        target = actions[index : index + k]
        inputs = {
            "real": (images[index], sentences[index]),
            "other-image": (images[int(sample["other_index"])], sentences[index]),
            "other-sentence": (images[index], other_sentences[task]),
        }
        predictions = {
            condition: np.asarray(
                predict(image, states[index].copy(), sentence, k, index),
                dtype=float,
            )
            for condition, (image, sentence) in inputs.items()
        }
        predictions["hold"] = np.repeat(states[index][None], k, axis=0)
        predictions["mean-action"] = np.repeat(means[task][None], k, axis=0)
        for condition, prediction in predictions.items():
            if prediction.shape != (k, 6) or not np.isfinite(prediction).all():
                raise FrameCheckError(
                    f"{condition} prediction at frame {index} has shape {prediction.shape}, expected {(k, 6)}, or is non-finite"
                )
            absolute = np.abs(prediction - target)
            bucket = errors[task][condition]
            bucket["steps"].append(absolute)
            bucket["first"].append(absolute[0])
            bucket["frames"] += 1

    result = {"tasks": {}}
    for task in groups:
        result["tasks"][task] = {}
        for condition in names:
            bucket = errors[task][condition]
            if bucket["frames"]:
                metrics = _metrics(bucket["steps"], bucket["first"], bucket["frames"])
                if condition != "real":
                    metrics.pop("per_joint_mae")
                result["tasks"][task][condition] = metrics
        real = result["tasks"][task].get("real")
        hold = result["tasks"][task].get("hold")
        if real is not None and hold is not None:
            real["hold_ratio"] = None if hold["mae"] == 0 else float(real["mae"] / hold["mae"])
    return result


def _load_path_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise FrameCheckError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _json_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FrameCheckError(f"cannot read {path} as JSON: {error}") from None
    if not isinstance(value, dict):
        raise FrameCheckError(f"{path} is not a JSON object")
    return value


def parse_checkpoints(values: list[str]) -> dict[str, Path]:
    checkpoints = {}
    for value in values:
        if value.count("=") != 1:
            raise FrameCheckError(f"--checkpoint must be NAME=DIR, got {value!r}")
        name, folder_text = value.split("=", 1)
        if not name or not folder_text:
            raise FrameCheckError(f"--checkpoint must have a non-empty NAME and DIR, got {value!r}")
        if name in checkpoints:
            raise FrameCheckError(f"duplicate checkpoint name {name!r}")
        folder = Path(folder_text)
        if not folder.is_dir():
            raise FrameCheckError(f"checkpoint folder does not exist: {folder}")
        for filename in ("config.json", "policy_preprocessor.json"):
            _json_object(folder / filename)
        if (folder / "adapter_config.json").exists():
            _json_object(folder / "adapter_config.json")
        checkpoints[name] = folder.resolve()
    return checkpoints


def _colab():
    return _load_path_module("frame_check_colab_train", Path(__file__).with_name("colab_train.py"))


def _info_features(folder: Path) -> dict:
    features = _json_object(folder / "meta" / "info.json").get("features")
    if not isinstance(features, dict):
        raise FrameCheckError(f"{folder / 'meta' / 'info.json'} has no features object")
    return features


def is_sort_dataset(folder: Path) -> bool:
    features = _info_features(folder)
    return IMAGE_KEY not in features and any(camera in features for camera in SORT_CAMERAS)


def check_sort_checkpoint(folder: Path) -> None:
    """A policy judged on the sorting data must take both cameras and must not take the cube's true pose."""
    inputs = _json_object(folder / "config.json").get("input_features")
    if not isinstance(inputs, dict):
        raise FrameCheckError(f"{folder / 'config.json'} has no input_features object")
    if "observation.environment_state" in inputs:
        raise FrameCheckError(f"{folder} takes observation.environment_state, the privileged cube pose")
    steps = _json_object(folder / "policy_preprocessor.json").get("steps")
    rename = {}
    for step in steps if isinstance(steps, list) else []:
        if isinstance(step, dict) and step.get("registry_name") == "rename_observations_processor":
            config = step.get("config")
            rename = config.get("rename_map") if isinstance(config, dict) else None
    if not isinstance(rename, dict) or not all(isinstance(value, str) for value in rename.values()):
        raise FrameCheckError(f"{folder / 'policy_preprocessor.json'} has a malformed rename_map")
    for camera in SORT_CAMERAS:
        if rename.get(camera, camera) not in inputs:
            raise FrameCheckError(f"{folder} has no policy input for {camera}")


def validate_dataset_folder(folder: Path) -> Path:
    if not folder.is_dir():
        raise FrameCheckError(f"dataset folder does not exist: {folder}")
    features = _info_features(folder)
    cameras = SORT_CAMERAS if is_sort_dataset(folder) else (IMAGE_KEY,)
    for key in (*cameras, STATE_KEY, ACTION_KEY):
        if key not in features:
            raise FrameCheckError(f"dataset has no {key!r} feature")
    return folder.resolve()


def load_dataset_arrays(folder: Path):
    """Load local v3 metadata/columns and decode only images needed by the deterministic sample."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id=f"local/{folder.name}", root=folder, return_uint8=True)
    columns = dataset.select_columns(["episode_index", "task_index", STATE_KEY, ACTION_KEY])[:]
    episode_indices = np.asarray(columns["episode_index"], dtype=int)
    task_indices = np.asarray(columns["task_index"], dtype=int)
    states = np.asarray(columns[STATE_KEY], dtype=float)
    actions = np.asarray(columns[ACTION_KEY], dtype=float)
    try:
        sentences = np.asarray([str(dataset.meta.tasks.iloc[index].name) for index in task_indices], dtype=object)
    except (IndexError, KeyError, TypeError) as error:
        raise FrameCheckError(f"cannot map dataset task indices to sentences: {error}") from None
    return dataset, episode_indices, sentences, states, actions


def _hwc_uint8(item, key: str, index: int) -> np.ndarray:
    if key not in item:
        raise FrameCheckError(f"dataset frame {index} has no {key!r}")
    image = item[key]
    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] in (1, 3, 4):
        image = np.moveaxis(image, 0, -1)
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all() or image.size == 0 or image.min() < 0 or image.max() > 1:
            raise FrameCheckError(f"dataset frame {index} has invalid normalized image values")
        image = np.rint(image * 255).astype(np.uint8)
    if image.ndim != 3 or image.dtype != np.uint8:
        raise FrameCheckError(f"dataset frame {index} image must be HWC uint8, got {image.shape} {image.dtype}")
    return image


def load_sample_images(dataset, indices: set[int], keys: tuple[str, ...] | None = None) -> dict:
    """The policy camera of each frame, or with `keys` a {camera: image} dict of those cameras."""
    images = {}
    for index in sorted(indices):
        item = dataset[index]
        if keys is None:
            images[index] = _hwc_uint8(item, IMAGE_KEY, index)
        else:
            images[index] = {key: _hwc_uint8(item, key, index) for key in keys}
    return images


def _policy_action_steps(policy) -> int:
    candidates = [policy, getattr(policy, "base_model", None)]
    get_base = getattr(policy, "get_base_model", None)
    if callable(get_base):
        candidates.append(get_base())
    for candidate in candidates:
        config = getattr(candidate, "config", None)
        value = getattr(config, "n_action_steps", None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    raise FrameCheckError("the loaded policy config has no positive n_action_steps")


def make_policy_predictor(checkpoint: Path, device: str, cameras: tuple[str, ...] | None = None):
    server_path = Path(__file__).with_name("lerobot_policy_server.py")
    server = _load_path_module("frame_check_policy_server", server_path)
    server.fp32_expert_from_env(os.environ)    # as serve() does: without it an fp32-trained expert is rounded to bf16 at load
    # naming one camera stops the server's loader calling two cameras ambiguous; both are fed below
    loaded = server.load(str(checkpoint), None if cameras is None else cameras[0], device)
    torch, policy, pre, post, camera_key, state_key = loaded
    n_action_steps = _policy_action_steps(policy)

    def predict(image, state, sentence, k, seed):
        policy.reset()
        torch.manual_seed(int(seed))
        predicted = []
        views = {camera_key: image} if cameras is None else {key: image[key] for key in cameras}
        with torch.no_grad():
            for _ in range(k):
                batch = {
                    state_key: torch.tensor(state, dtype=torch.float32),
                    **{key: torch.from_numpy(np.asarray(view).copy()).permute(2, 0, 1).float() / 255.0
                       for key, view in views.items()},
                    "task": str(sentence),
                }
                action = post(policy.select_action(pre(batch)))
                predicted.append(np.asarray(action.detach().cpu(), dtype=float).reshape(-1))
        return np.stack(predicted)

    return torch, policy, predict, n_action_steps


def force_offline() -> None:
    """Prevent lazy Hugging Face, datasets, and transformers imports from reaching the network."""
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[name] = "1"


def format_table(checkpoint_results: dict, groups=TASKS) -> str:
    header = f"{'checkpoint':<18} {'task':<6} {'condition':<15} {'frames':>6} {'steps':>6} {'mae':>11} {'first':>11} {'real/hold':>11}"
    lines = [header, "-" * len(header)]
    for checkpoint, result in checkpoint_results.items():
        for task in groups:
            conditions = result["tasks"][task]
            for condition in ("real", "other-image", "other-sentence"):
                metric = conditions[condition]
                ratio = metric.get("hold_ratio")
                ratio_text = "-" if ratio is None else f"{ratio:.6f}"
                lines.append(
                    f"{checkpoint:<18} {task:<6} {condition:<15} {metric['frames']:>6} {metric['steps']:>6} "
                    f"{metric['mae']:>11.6f} {metric['first_mae']:>11.6f} {ratio_text:>11}"
                )
                if condition == "real":
                    joint_text = " ".join(f"j{i}={value:.6f}" for i, value in enumerate(metric["per_joint_mae"]))
                    lines.append(f"{'':<18} {'':<6} {'real joints':<15} {joint_text}")
            for condition in ("hold", "mean-action"):
                metric = conditions[condition]
                lines.append(
                    f"{checkpoint:<18} {task:<6} {'data:' + condition:<15} {metric['frames']:>6} {metric['steps']:>6} "
                    f"{metric['mae']:>11.6f} {metric['first_mae']:>11.6f} {'-':>11}"
                )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = FailParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument(
        "--episodes",
        help="sample only from these episodes, e.g. 0,1,100,101 (at least two per task; --episodes-per-task still caps)",
    )
    parser.add_argument("--episodes-per-task", type=int, default=10, help="per tray on a sorting dataset")
    parser.add_argument("--trays", help="sorting datasets only: judge these trays, e.g. left (default: all three)")
    parser.add_argument("--bar", default="0.5", help="sorting datasets: the real/hold mark each tray must be below "
                        "(0.5 is docs/BARS.md bar 6; the memorize test asks 0.2)")
    parser.add_argument("--frames-per-episode", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--runs-dir", default="runs")
    return parser


def parse_bar(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise FrameCheckError(f"--bar must be a number above 0 and at most 1, got {text[:20]!r}") from None
    if not 0 < value <= 1:               # also refuses nan and inf
        raise FrameCheckError(f"--bar must be a number above 0 and at most 1, got {text[:20]!r}")
    return value


def judge_trays(record: dict, args, groups) -> tuple[dict, list[str], bool]:
    """docs/BARS.md bar 6 on each tray of each checkpoint: the stored verdicts, the lines to print, any missing ratio."""
    bar = _load_path_module("frame_check_learning_bar", Path(__file__).with_name("learning_bar.py"))
    notes = []
    if len(groups) < len(TRAYS):
        notes.append(f"trays checked: {', '.join(groups)} only")
    if (args.episodes_per_task, args.frames_per_episode, args.horizon) != (10, 5, 50):
        notes.append("not the bar's default sampling")
    if args.episodes is not None:
        notes.append("listed episodes only")
    suffix = f" ({'; '.join(notes)})" if notes else ""
    stored, lines, missing = {}, [], False
    for name in record["results"]:
        limit = parse_bar(args.bar)
        ratios, met = bar.judge_tasks(record, name, groups, bar=limit)
        stored[name] = {"ratios": ratios, "met": met, "bar": limit}
        shown = " ".join(f"{tray}={'missing' if value is None else format(value, '.3f')}" for tray, value in ratios.items())
        if met is None:
            missing = True
            lines.append(f"{bar.NO_VERDICT}: {name} {shown}{suffix}")
        else:
            lines.append(f"LEARNING BAR {'MET' if met else 'NOT MET'} {name} (real/hold < {limit} on each tray): {shown}{suffix}")
    return stored, lines, missing


def run(args) -> Path:
    dataset_path = validate_dataset_folder(Path(args.dataset))
    checkpoints = parse_checkpoints(args.checkpoint)
    if args.episodes_per_task < 1 or args.frames_per_episode < 1 or args.horizon < 1:
        raise FrameCheckError("sampling counts and horizon must be positive")
    parse_bar(args.bar)
    listed = None if args.episodes is None else parse_episodes(args.episodes)
    cameras, groups, metadata = None, TASKS, None
    if is_sort_dataset(dataset_path):
        cameras = SORT_CAMERAS
        groups = TRAYS if args.trays is None else tuple(args.trays.split(","))
        if not set(groups) <= set(TRAYS) or len(set(groups)) != len(groups):
            raise FrameCheckError(f"--trays must list distinct trays from {', '.join(TRAYS)}")
        colab = _colab()
        try:
            trays = colab.read_sort_trays(dataset_path)
        except colab.SortDataError as error:
            raise FrameCheckError(str(error)) from None
        metadata = {episode: tray for tray, held in trays.items() for episode in held}
        for checkpoint in checkpoints.values():
            check_sort_checkpoint(checkpoint)
    elif args.trays is not None:
        raise FrameCheckError("--trays applies to a sorting dataset only")
    force_offline()

    root = Path(__file__).resolve().parents[1]
    run_folder_module = _load_path_module("frame_check_run_folder", root / "src" / "rll" / "run_folder.py")
    if listed is None:
        output = run_folder_module.new_run_folder(Path(args.runs_dir), "frame-check")

    dataset, episode_indices, sentences, states, actions = load_dataset_arrays(dataset_path)
    episodes = describe_episodes(episode_indices, sentences, TASKS if cameras is None else TRAYS)
    if metadata is not None:
        wrong = next((e["episode"] for e in episodes if metadata.get(e["episode"]) != e["task"]), None)
        if wrong is not None or len(episodes) != len(metadata):
            what = f"episode {wrong}" if wrong is not None else "the episode count"
            raise FrameCheckError(f"{what}: the loaded frames and the dataset's metadata disagree")
    samples = sample_frames(episodes, args.episodes_per_task, args.frames_per_episode, listed, groups)
    if listed is not None:  # only the dataset can say a listed episode is unknown, so refuse before making a folder
        output = run_folder_module.new_run_folder(Path(args.runs_dir), "frame-check")
    image_indices = {int(sample[key]) for sample in samples for key in ("index", "other_index")}
    if cameras is None:
        images = load_sample_images(dataset, image_indices)
    else:
        images = load_sample_images(dataset, image_indices, cameras)

    results = {}
    action_steps = {}
    for name, checkpoint in checkpoints.items():
        if cameras is None:
            torch, policy, predict, n_action_steps = make_policy_predictor(checkpoint, args.device)
        else:
            torch, policy, predict, n_action_steps = make_policy_predictor(checkpoint, args.device, cameras)
        action_steps[name] = n_action_steps
        results[name] = evaluate_frames(
            images, states, sentences, actions, samples, predict, args.horizon, n_action_steps, groups
        )
        del predict, policy
        if args.device == "cuda":
            torch.cuda.empty_cache()

    table = format_table(results, groups)
    record = {
        "command": [str(value) for value in sys.argv],
        "dataset": str(dataset_path),
        "checkpoints": {name: str(path) for name, path in checkpoints.items()},
        "device": args.device,
        "sampling": {
            "episodes_per_task": args.episodes_per_task,
            "frames_per_episode": args.frames_per_episode,
            "horizon": args.horizon,
            "samples": samples,
            "frames_used": {task: sum(sample["task"] == task for sample in samples) for task in groups},
            "policy_n_action_steps": action_steps,
        },
        "results": results,
    }
    if listed is not None:
        record["sampling"]["episodes"] = sorted({sample["episode"] for sample in samples})
    verdicts, missing = [], False
    if cameras is not None:
        record["cameras"] = list(cameras)
        record["learning_bar"], verdicts, missing = judge_trays(record, args, groups)
        table += "".join(f"{line}\n" for line in verdicts)
    try:
        (output / "table.txt").write_text(table)
        (output / "result.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError) as error:
        raise FrameCheckError(f"cannot write results in {output}: {error}") from None
    print(table, end="")
    if missing:
        raise FrameCheckError(f"a tray has no real/hold ratio; the numbers are in {output}")
    return output


def main(argv=None) -> int:
    try:
        args = build_parser().parse_args(argv)
        output = run(args)
    except (FrameCheckError, SystemExit) as error:
        if isinstance(error, SystemExit) and error.code == 0:     # --help is not a failure
            return 0
        print(f"FAIL: {error}")
        return 1
    except Exception as error:  # noqa: BLE001 - command-line tools report malformed local/model inputs without tracebacks
        print(f"FAIL: {type(error).__name__}: {error}")
        return 1
    print(f"PASS: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
