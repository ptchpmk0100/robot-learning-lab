"""A LeRobot policy served over a pipe to the harness (S1/A2). Run it in the LeRobot environment, as `rll.policy_harness`
does for `--policy lerobot:CHECKPOINT_DIR` (CPU) or `--policy lerobot-cuda:CHECKPOINT_DIR`:

    env -u PYTHONPATH uv run --project tools/lerobot_check python tools/lerobot_policy_server.py --checkpoint DIR

DIR is a LeRobot pretrained_model folder (`config.json`, weights, and the saved pre- and post-processors). The wire format is
`src/rll/policy_wire.py`, loaded by path so this file never imports the `rll` package (it needs numpy 2.5, LeRobot needs
numpy<2.3). Each request carries the six joint positions, the 96x128 policy-camera image and the sentence; the reply is the six
joint targets. The camera: if the policy has exactly one image input it is fed that one whatever it is called (a SmolVLA trained with
`--rename_map` has `camera1`); with several, name the real one with `--camera-key`. LoRA adapter checkpoints are loaded on
their configured base model and served without merging the adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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
         temporal_ensemble: float | None = None):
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
    camera_key = resolve_camera_key(images, read_rename_map(folder), camera_key)
    state_keys = [k for k, f in cfg.input_features.items() if f.type.name == "STATE"]
    if len(state_keys) != 1:
        raise SystemExit(f"expected one state input, the policy has {state_keys}")
    return torch, policy, pre, post, camera_key, state_keys[0]


def serve(checkpoint: str, camera_key: str | None, device: str = "cpu", n_action_steps: int | None = None,
          temporal_ensemble: float | None = None) -> int:
    import numpy as np

    stdout = isolate_protocol_stdout()      # before anything is imported: library prints go to stderr
    torch, policy, pre, post, camera_key, state_key = load(checkpoint, camera_key, device, n_action_steps, temporal_ensemble)
    stdin = sys.stdin.buffer
    episode_seed, action_position = None, 0
    while True:
        try:
            payload = wire.read_frame(stdin)
            if payload is None:
                return 0
            header, image = wire.decode_request(payload)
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
                wire.write_frame(stdout, wire.encode_reply(ok=True))
                continue
            if episode_seed is None:
                raise ValueError("act request arrived before a reset with an episode_seed")
            seed_bytes = f"{episode_seed}:{action_position}".encode()
            action_seed = int.from_bytes(hashlib.blake2b(seed_bytes, digest_size=8).digest(), "little")
            torch.manual_seed(action_seed)
            action_position += 1
            batch = {state_key: torch.tensor(header["state"], dtype=torch.float32),
                     camera_key: torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0,
                     "task": header["sentence"]}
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
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--n-action-steps", type=int, default=None,
                        help="actions executed per prediction (default: the checkpoint's own)")
    parser.add_argument("--temporal-ensemble", type=float, default=None,
                        help="temporal ensemble coefficient (ACT); executes one action per prediction")
    args = parser.parse_args()
    return serve(args.checkpoint, args.camera_key, args.device, args.n_action_steps, args.temporal_ensemble)


if __name__ == "__main__":
    sys.exit(main())
