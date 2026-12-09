"""A LeRobot policy served over a pipe to the harness (S1/A2). Run it in the LeRobot environment, as `rll.policy_harness`
does for `--policy lerobot:CHECKPOINT_DIR`:

    env -u PYTHONPATH uv run --project tools/lerobot_check python tools/lerobot_policy_server.py --checkpoint DIR

DIR is a LeRobot pretrained_model folder (`config.json`, weights, and the saved pre- and post-processors). The wire format is
`src/rll/policy_wire.py`, loaded by path so this file never imports the `rll` package (it needs numpy 2.5, LeRobot needs
numpy<2.3). Each request carries the six joint positions, the 96x128 policy-camera image and the sentence; the reply is the six
joint targets. Not supported yet, and refused at start-up: LoRA adapter checkpoints (a folder holding `adapter_config.json`).
The camera: if the policy has exactly one image input it is fed that one whatever it is called (a SmolVLA trained with
`--rename_map` has `camera1`); with several, name the real one with `--camera-key`."""
from __future__ import annotations

import argparse
import json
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


def load(checkpoint: str, camera_key: str | None):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    folder = Path(checkpoint)
    if not (folder / "config.json").is_file():
        raise SystemExit(f"{folder} has no config.json: it is not a LeRobot pretrained_model folder")
    if (folder / "adapter_config.json").is_file():
        raise SystemExit(f"{folder} holds a LoRA adapter, which this server does not load yet")
    cfg = PreTrainedConfig.from_pretrained(str(folder))
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = get_policy_class(cfg.type).from_pretrained(str(folder), config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(folder), **device_overrides(folder, cfg.device))
    images = list(cfg.image_features)
    if camera_key is None:
        if len(images) != 1:
            raise SystemExit(f"the policy has {len(images)} image inputs ({images}); name the real one with --camera-key")
        camera_key = images[0]
    elif camera_key not in images:
        raise SystemExit(f"--camera-key {camera_key!r} is not an image input of the policy ({images})")
    state_keys = [k for k, f in cfg.input_features.items() if f.type.name == "STATE"]
    if len(state_keys) != 1:
        raise SystemExit(f"expected one state input, the policy has {state_keys}")
    return torch, policy, pre, post, camera_key, state_keys[0]


def serve(checkpoint: str, camera_key: str | None) -> int:
    import numpy as np

    stdout = isolate_protocol_stdout()      # before anything is imported: library prints go to stderr
    torch, policy, pre, post, camera_key, state_key = load(checkpoint, camera_key)
    stdin = sys.stdin.buffer
    while True:
        payload = wire.read_frame(stdin)
        if payload is None:
            return 0
        header, image = wire.decode_request(payload)
        try:
            if header["op"] == "close":
                return 0
            if header["op"] == "reset":
                policy.reset()
                wire.write_frame(stdout, wire.encode_reply(ok=True))
                continue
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
    args = parser.parse_args()
    return serve(args.checkpoint, args.camera_key)


if __name__ == "__main__":
    sys.exit(main())
