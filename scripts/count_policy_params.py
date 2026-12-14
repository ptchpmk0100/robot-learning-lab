"""Count the parameters of LeRobot policies without loading weights (meta device, CPU, no download). Diagnosis only.

    env -u PYTHONPATH memgate run 4000 -- uv run --project tools/lerobot_check python scripts/count_policy_params.py act smolvla vqbet

Each name is a LeRobot 0.7.0 policy type. The policy is built on the torch "meta" device from its default config with fixed
dummy features (state 14 values, one 3x224x224 image, action 14 values; change them with --state, --action-dim, --image),
so the counts are for those shapes: the real sorting data (6 or 9 state values, two 240x320 images) changes some counts a little.
Prints one `RESULT <name> total=<n> trainable_default=<n>` line per policy, or `FAIL <name> <error>` (the build can need weights
from the Hub for some policies; that is a FAIL line, not a count). Exits 1 if any name failed or none was given. Run it inside
tools/lerobot_check: lerobot is never imported in the main environment, and the pure helpers here need no lerobot.
"""
from __future__ import annotations

import argparse
import sys


def parse_image(text: str) -> tuple[int, int, int]:
    """'3x224x224' -> (3, 224, 224); ValueError on anything else."""
    parts = text.lower().split("x")
    if len(parts) != 3 or not all(p.isdigit() and int(p) > 0 for p in parts):
        raise ValueError(f"image shape must look like 3x224x224, not {text!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def result_line(name: str, total: int, trainable: int) -> str:
    return f"RESULT {name} total={total} trainable_default={trainable}"


def fail_line(name: str, error: Exception) -> str:
    return f"FAIL {name} {type(error).__name__}: {' '.join(str(error).split())[:300]}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="policy types, for example act smolvla")
    parser.add_argument("--state", type=int, default=14)
    parser.add_argument("--action-dim", type=int, default=14)
    parser.add_argument("--image", default="3x224x224")
    args = parser.parse_args(argv)
    try:
        if not args.names:
            raise ValueError("give at least one policy type")
        if args.state < 1 or args.action_dim < 1:
            raise ValueError("--state and --action-dim must be at least 1")
        image = parse_image(args.image)
    except ValueError as error:
        print(f"FAIL: {error}")
        return 1
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.factory import get_policy_class, make_policy_config

    failed = False
    for name in args.names:
        try:
            config = make_policy_config(name)
            config.input_features = {"observation.state": PolicyFeature(FeatureType.STATE, (args.state,)),
                                     "observation.images.top": PolicyFeature(FeatureType.VISUAL, image)}
            config.output_features = {"action": PolicyFeature(FeatureType.ACTION, (args.action_dim,))}
            if hasattr(config, "device"):
                config.device = "cpu"
            with torch.device("meta"):
                model = get_policy_class(name)(config)
            total = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(result_line(name, total, trainable))
        except Exception as error:  # noqa: BLE001  a policy that cannot be built here is reported, the others go on
            failed = True
            print(fail_line(name, error))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
