"""A LeRobot policy served over a pipe to the harness (S1/A2). Run it in the LeRobot environment, as `rll.policy_harness`
does for `--policy lerobot:CHECKPOINT_DIR` (CPU) or `--policy lerobot-cuda:CHECKPOINT_DIR`:

    env -u PYTHONPATH uv run --project tools/lerobot_check python tools/lerobot_policy_server.py --checkpoint DIR

DIR is a LeRobot pretrained_model folder (`config.json`, weights, and the saved pre- and post-processors). The wire format is
`src/rll/policy_wire.py`, loaded by path so this file never imports the `rll` package (it needs numpy 2.5, LeRobot needs
numpy<2.3). Each request carries the six joint positions, the camera image or images and the sentence; the reply is the six
joint targets. One camera (the default): if the policy has exactly one image input it is fed that one whatever it is called (a
SmolVLA trained with `--rename_map` has `camera1`); with several, name the real one with `--camera-key`. Named cameras
(`--cameras front,wrist`, the sorting task): camera NAME is fed as `observation.images.NAME`, which the checkpoint's saved
rename map may turn into another input (`camera1`). A checkpoint with an image input that no camera fills, or that two cameras
fill, is refused; only SmolVLA's placeholder slots may stay empty. LoRA adapter checkpoints are loaded on
their configured base model and served without merging the adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rll"))
import policy_wire as wire


def isolate_protocol_stdout():
    """The binary stream the replies go on. File descriptor 1 itself is pointed at stderr, so a print by a library (LeRobot's
    from_pretrained prints 'Loading weights from local directory' on stdout) cannot land in the middle of the framed replies:
    the S1/A4 smoke run died with a MemoryError when the harness read that text as a frame length."""
    sys.stdout.flush()
    protocol = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return protocol


def device_overrides(folder: Path, device: str) -> dict:
    """Keyword arguments for make_pre_post_processors that put the preprocessor's device step on `device`. A checkpoint trained
    on a GPU saves `device: cuda` in policy_preprocessor.json and refuses to load where CUDA is missing (the Colab checkpoints
    are scored on this machine's CPU). Nothing to override if the file is unreadable or has no device step."""
    try:
        steps = json.loads((Path(folder) / "policy_preprocessor.json").read_text()).get("steps", [])
    except (OSError, ValueError, AttributeError):
        return {}
    if isinstance(steps, list) and any(isinstance(s, dict) and s.get("registry_name") == "device_processor" for s in steps):
        return {"preprocessor_overrides": {"device_processor": {"device": device}}}
    return {}


def read_rename_map(folder: Path) -> dict[str, str]:
    """Return the saved observation rename map, or no renames when the processor file cannot describe one."""
    try:
        steps = json.loads((Path(folder) / "policy_preprocessor.json").read_text()).get("steps", [])
    except (OSError, ValueError, AttributeError):
        return {}
    if not isinstance(steps, list):
        return {}
    for step in steps:
        if not isinstance(step, dict) or step.get("registry_name") != "rename_observations_processor":
            continue
        config = step.get("config")
        rename_map = config.get("rename_map") if isinstance(config, dict) else None
        if not isinstance(rename_map, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                       for k, v in rename_map.items()):
            return {}
        return rename_map
    return {}


def resolve_camera_key(image_features: list[str], rename_map: dict[str, str], camera_key: str | None) -> str:
    """Choose the source observation key the server feeds before the saved preprocessor applies its renames."""
    images = list(image_features)
    image_set = set(images)
    rename_sources = [source for source, target in rename_map.items() if target in image_set]
    choices = list(dict.fromkeys([*images, *rename_sources]))
    if camera_key is not None:
        if camera_key in choices:
            return camera_key
        raise SystemExit(f"--camera-key {camera_key!r} is not valid; valid choices are {choices}")
    if len(rename_sources) == 1:
        return rename_sources[0]
    if len(images) == 1:
        return images[0]
    raise SystemExit(f"the policy camera is ambiguous; use --camera-key with one of {choices}")


def parse_cameras(text: str) -> list[str]:
    names = text.split(",")
    if not all(re.fullmatch(r"[A-Za-z0-9_]+", n) for n in names) or len(set(names)) != len(names):
        raise SystemExit(f"--cameras wants distinct camera names separated by commas, got {text!r}")
    return names


def resolve_camera_map(policy_type: str, image_features: list[str], rename_map: dict[str, str],
                       cameras: list[str]) -> dict[str, str]:
    """{observation key the server feeds: camera name}. The saved preprocessor renames keys before the policy sees them, so a
    camera reaches the input its key is renamed to, or the input of the same name. Every image input must get exactly one
    camera, except SmolVLA's placeholder slots (cameraN, empty_camera_N) that no rename points to: it pads those itself. A
    camera that no input takes is not fed."""
    keys = {f"observation.images.{name}": name for name in cameras}
    feeds: dict[str, str] = {}
    for target in image_features:
        renamed = [source for source, to in rename_map.items() if to == target]
        sources = [source for source in renamed if source in keys]
        if target in keys and target not in rename_map:
            sources.append(target)
        if len(sources) > 1:
            raise SystemExit(f"the camera mapping is ambiguous: {target} is fed by {sources}")
        if sources:
            feeds[sources[0]] = keys[sources[0]]
            continue
        placeholder = re.fullmatch(r"observation\.images\.(camera|empty_camera_)\d+", target)
        if renamed or not (policy_type == "smolvla" and placeholder):
            raise SystemExit(f"the checkpoint needs a camera the request lacks: input {target}"
                             f"{f' (renamed from {renamed})' if renamed else ''}; the request has {cameras}")
    if not feeds:
        raise SystemExit(f"no image input of the checkpoint matches the cameras {cameras}: inputs {image_features}, "
                         f"rename map {rename_map}")
    return feeds


def read_adapter_base(folder: Path) -> str:
    """The base model a LoRA adapter was trained on (adapter_config.json, `base_model_name_or_path`). A missing or unusable file
    ends the server with the reason, never a wrong load."""
    path = Path(folder) / "adapter_config.json"
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise SystemExit(f"{path} cannot be read as JSON ({type(err).__name__}): the adapter cannot be loaded") from None
    base = config.get("base_model_name_or_path") if isinstance(config, dict) else None
    if not isinstance(base, str) or not base:
        raise SystemExit(f"{path} has no base_model_name_or_path: the base model the adapter was trained on is unknown")
    return base


def check_adapter_files(folder: Path) -> None:
    folder = Path(folder)
    if (folder / "adapter_model.safetensors").is_file() and not (folder / "adapter_config.json").is_file():
        raise SystemExit(f"{folder} has adapter_model.safetensors but no adapter_config.json: not a loadable LoRA adapter")


def execution_overrides(chunk_size: int, n_action_steps: int | None, temporal_ensemble: float | None) -> dict:
    """Config fields that change how many predicted actions are executed, without retraining (default: none, the checkpoint's
    own). `n_action_steps` runs that many actions of each predicted chunk before predicting again (1..chunk_size); a temporal
    ensemble coefficient predicts every step and averages the overlapping chunks (ACT), so it needs n_action_steps 1."""
    if n_action_steps is not None and temporal_ensemble is not None:
        raise SystemExit("--n-action-steps and --temporal-ensemble cannot be used together (an ensemble executes 1 step)")
    if n_action_steps is not None:
        if not 1 <= n_action_steps <= chunk_size:
            raise SystemExit(f"--n-action-steps {n_action_steps} is outside 1..{chunk_size} (the checkpoint's chunk_size)")
        return {"n_action_steps": n_action_steps}
    if temporal_ensemble is not None:
        if not math.isfinite(temporal_ensemble):
            raise SystemExit("--temporal-ensemble must be a finite number")
        return {"temporal_ensemble_coeff": temporal_ensemble, "n_action_steps": 1}
    return {}


def load(checkpoint: str, camera_key: str | None, device: str = "cpu", n_action_steps: int | None = None,
         temporal_ensemble: float | None = None, cameras: list[str] | None = None):
    """The fifth item returned is the one image key to feed or, with `cameras`, the map of resolve_camera_map."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    folder = Path(checkpoint)
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested, but CUDA is not available")
    if not (folder / "config.json").is_file():
        raise SystemExit(f"{folder} has no config.json: it is not a LeRobot pretrained_model folder")
    check_adapter_files(folder)
    cfg = PreTrainedConfig.from_pretrained(str(folder))
    cfg.device = device
    overrides = execution_overrides(getattr(cfg, "chunk_size", 0), n_action_steps, temporal_ensemble)
    for name, value in overrides.items():
        if not hasattr(cfg, name):
            raise SystemExit(f"the {cfg.type} policy has no {name}: this execution option does not apply to it")
        setattr(cfg, name, value)
    if (folder / "adapter_config.json").is_file():
        # A LoRA run saves only the adapter. The base policy is built from the model it was trained on, then the adapter is
        # applied and left UNMERGED, as LeRobot itself runs one (a merge differs only by float rounding, but nothing needs it).
        # SmolVLA draws fresh flow-matching noise per chunk: two calls differ unless torch is seeded before each.
        from peft import PeftConfig, PeftModel
        base = read_adapter_base(folder)
        policy = get_policy_class(cfg.type).from_pretrained(base, config=cfg)
        policy = PeftModel.from_pretrained(policy, str(folder), config=PeftConfig.from_pretrained(str(folder)),
                                           is_trainable=False)
    else:
        policy = get_policy_class(cfg.type).from_pretrained(str(folder), config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(folder), **device_overrides(folder, cfg.device))
    images = list(cfg.image_features)
    if cameras is None:
        camera_key = resolve_camera_key(images, read_rename_map(folder), camera_key)
    else:
        camera_key = resolve_camera_map(cfg.type, images, read_rename_map(folder), cameras)
        unused = [name for name in cameras if name not in camera_key.values()]
        print(f"cameras fed: {camera_key}" + (f"; not used by this checkpoint: {unused}" if unused else ""), file=sys.stderr)
    state_keys = [k for k, f in cfg.input_features.items() if f.type.name == "STATE"]
    if len(state_keys) != 1:
        raise SystemExit(f"expected one state input, the policy has {state_keys}")
    return torch, policy, pre, post, camera_key, state_keys[0]


TRAY_SENTENCES = tuple(f"Put the green cube in the {name} tray." for name in ("left", "middle", "right"))


def state_for(state: list, sentence: str, state_dim: int) -> list:
    """The state fed to the policy. Unchanged when the checkpoint takes as many values as the request carries (every
    checkpoint before the all-tray ACT). A nine-value checkpoint is fed the six joints plus the tray one-hot (left,
    middle, right) read from the sentence, as `scripts/add_tray_state.py` writes it into the training data."""
    if state_dim is None or state_dim == len(state):
        return state
    if state_dim != 9 or len(state) != 6:
        raise ValueError(f"the checkpoint takes {state_dim} state values and the request carries {len(state)}")
    if sentence not in TRAY_SENTENCES:
        raise ValueError(f"cannot tell the tray from the sentence {sentence!r}")
    return [*state, *(1.0 if sentence == own else 0.0 for own in TRAY_SENTENCES)]


CHUNK_LOG_ENV = "LEROBOT_CHUNK_LOG"


class ChunkLog:
    """One line `episode_seed action_position` per model call, written as it happens (so the last episode is complete without
    a close). Checks the number of actions executed per prediction: positions in an episode are 0, K, 2K, ... Off unless the
    environment variable names a file; the file is opened with mode "x" and an existing one is refused, never overwritten."""

    def __init__(self, path) -> None:
        try:
            self._file = open(path, "x", encoding="utf-8")  # noqa: SIM115  kept open for the life of the server
        except OSError as err:
            raise SystemExit(f"FAIL: cannot create the chunk log {path}: {err}") from None
        self._context = (-1, -1)

    def at(self, episode_seed: int, action_position: int) -> None:
        self._context = (episode_seed, action_position)

    def wrap(self, policy) -> None:
        """Count calls of the method the policy's own select_action uses (SmolVLA `_get_action_chunk`, ACT `predict_action_chunk`).
        A LoRA-wrapped policy is unwrapped first: an attribute set on the wrapper is not the one the base policy looks up."""
        target = policy
        while hasattr(target, "get_base_model"):
            target = target.get_base_model()
        for name in ("_get_action_chunk", "predict_action_chunk"):
            original = getattr(target, name, None)
            if original is not None:
                break
        else:
            raise SystemExit("FAIL: the policy has neither _get_action_chunk nor predict_action_chunk to count")

        def counted(*args, **kwargs):
            self._file.write(f"{self._context[0]} {self._context[1]}\n")
            self._file.flush()
            return original(*args, **kwargs)

        setattr(target, name, counted)


FP32_EXPERT_ENV = "LEROBOT_FP32_EXPERT"


def _apply_fp32_expert() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import smolvla_fp32_expert

    smolvla_fp32_expert.apply()


def fp32_expert_from_env(environ, apply=_apply_fp32_expert) -> bool:
    """LEROBOT_FP32_EXPERT=1 builds SmolVLA's expert in fp32 (as tools/smolvla_fp32_expert.py does in training); unset or 0 leaves it."""
    value = environ.get(FP32_EXPERT_ENV, "0")
    if value not in ("0", "1"):
        raise SystemExit(f"FAIL: {FP32_EXPERT_ENV} must be 0 or 1, not {value!r}")
    if value == "1":
        apply()
    return value == "1"


def chunk_log_from_env(environ) -> ChunkLog | None:
    path = environ.get(CHUNK_LOG_ENV)
    return ChunkLog(path) if path else None


def serve(checkpoint: str, camera_key: str | None, device: str = "cpu", n_action_steps: int | None = None,
          temporal_ensemble: float | None = None, cameras: list[str] | None = None) -> int:
    import numpy as np

    stdout = isolate_protocol_stdout()      # before anything is imported: library prints go to stderr
    named = () if cameras is None else (cameras,)
    fp32_expert_from_env(os.environ, _apply_fp32_expert)    # before the policy is built, or the fp32 weights are rounded to bf16 at load
    torch, policy, pre, post, camera_key, state_key = load(checkpoint, camera_key, device, n_action_steps, temporal_ensemble,
                                                           *named)
    chunk_log = chunk_log_from_env(os.environ)
    if chunk_log is not None:
        chunk_log.wrap(policy)
    stdin = sys.stdin.buffer
    features = getattr(getattr(policy, "config", None), "input_features", None)     # test doubles carry none
    state_dim = int(features[state_key].shape[0]) if features else None
    episode_seed, action_position = None, 0
    while True:
        try:
            payload = wire.read_frame(stdin)
            if payload is None:
                return 0
            header, image = wire.decode_request(payload)
        except wire.WireFormatError as err:
            wire.write_frame(stdout, wire.encode_reply(ok=False, error=str(err)))
            continue
        except Exception as err:  # noqa: BLE001  malformed protocol input must end cleanly, without a traceback
            print(f"FAIL malformed policy request: {type(err).__name__}: {err}", file=sys.stderr)
            return 1
        try:
            if header["op"] == "close":
                return 0
            if header["op"] == "reset":
                episode_seed = header.get("episode_seed")
                if isinstance(episode_seed, bool) or not isinstance(episode_seed, int):
                    raise ValueError("reset request has no integer episode_seed")
                action_position = 0
                policy.reset()
                fed = {} if cameras is None else {"cameras": camera_key}
                wire.write_frame(stdout, wire.encode_reply(ok=True, **fed))
                continue
            if episode_seed is None:
                raise ValueError("act request arrived before a reset with an episode_seed")
            if cameras is None:
                if isinstance(image, dict):
                    raise ValueError("the request carries named images; this server was started without --cameras")
                feeds = {camera_key: image}
            else:
                if not isinstance(image, dict):
                    raise ValueError("the request carries no named images; this server was started with --cameras")
                lacking = sorted(set(camera_key.values()) - set(image))
                if lacking:
                    raise ValueError(f"the checkpoint needs camera(s) the request lacks: {lacking}")
                feeds = {key: image[name] for key, name in camera_key.items()}
            seed_bytes = f"{episode_seed}:{action_position}".encode()
            action_seed = int.from_bytes(hashlib.blake2b(seed_bytes, digest_size=8).digest(), "little")
            torch.manual_seed(action_seed)
            action_position += 1
            batch = {state_key: torch.tensor(state_for(header["state"], header["sentence"], state_dim),
                                                     dtype=torch.float32),
                     **{key: torch.from_numpy(value.copy()).permute(2, 0, 1).float() / 255.0
                        for key, value in feeds.items()},
                     "task": header["sentence"]}
            if chunk_log is not None:
                chunk_log.at(episode_seed, action_position - 1)
            with torch.no_grad():
                action = post(policy.select_action(pre(batch)))
            action = np.asarray(action.detach().cpu(), dtype=float).reshape(-1)
            wire.write_frame(stdout, wire.encode_reply(ok=True, action=[float(x) for x in action]))
        except Exception as err:    # noqa: BLE001  any failure of a request is reported to the harness, which decides what to do
            wire.write_frame(stdout, wire.encode_reply(ok=False, error=f"{type(err).__name__}: {err}"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--camera-key", default=None)
    parser.add_argument("--cameras", default=None, help="comma-separated names of the cameras each request carries")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--n-action-steps", type=int, default=None,
                        help="actions executed per prediction (default: the checkpoint's own)")
    parser.add_argument("--temporal-ensemble", type=float, default=None,
                        help="temporal ensemble coefficient (ACT); executes one action per prediction")
    args = parser.parse_args()
    if args.cameras is not None and args.camera_key is not None:
        parser.error("--cameras and --camera-key cannot be used together")
    named = {} if args.cameras is None else {"cameras": parse_cameras(args.cameras)}
    return serve(args.checkpoint, args.camera_key, args.device, args.n_action_steps, args.temporal_ensemble, **named)


if __name__ == "__main__":
    sys.exit(main())
