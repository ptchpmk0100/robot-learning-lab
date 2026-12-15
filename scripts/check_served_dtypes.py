"""Parameter dtypes of a SmolVLA policy AS THE POLICY SERVER BUILDS IT (tools/lerobot_policy_server.py:load), CPU, trains nothing.

    LEROBOT_FP32_EXPERT=1 env -u PYTHONPATH HF_HUB_OFFLINE=1 uv run --project tools/lerobot_check python scripts/check_served_dtypes.py \
        CHECKPOINT/pretrained_model [CAMERA_KEY]

Shows whether the served expert is bf16 (variable unset or 0) or fp32 (1). One FAIL line, exit 1, on any failure.
"""
import collections
import importlib.util
import os
import sys
from pathlib import Path


def main(argv) -> int:
    try:
        if not argv:
            raise SystemExit("usage: check_served_dtypes.py CHECKPOINT [CAMERA_KEY]")
        path = Path(__file__).resolve().parents[1] / "tools" / "lerobot_policy_server.py"
        spec = importlib.util.spec_from_file_location("lerobot_policy_server", path)
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)
        server.fp32_expert_from_env(os.environ)
        policy = server.load(argv[0], argv[1] if len(argv) > 1 else "observation.images.front", "cpu")[1]
        count = collections.Counter()
        for parameter in policy.parameters():
            count[str(parameter.dtype)] += parameter.numel()
    except BaseException as error:  # noqa: BLE001  one line, never a traceback
        print("FAIL: " + " ".join(f"{type(error).__name__}: {error}".splitlines())[:300], file=sys.stderr)
        return 1
    print(f"{server.FP32_EXPERT_ENV}={os.environ.get(server.FP32_EXPERT_ENV, '0')} served parameters by dtype (elements): {dict(count)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
