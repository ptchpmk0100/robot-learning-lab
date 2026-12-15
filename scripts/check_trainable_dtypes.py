"""Which dtypes do a SmolVLA policy's TRAINABLE parameters have, with and without config.dtype? CPU, reads one checkpoint, trains nothing.

    env -u PYTHONPATH HF_HUB_OFFLINE=1 uv run --project tools/lerobot_check python scripts/check_trainable_dtypes.py \
        CHECKPOINT/pretrained_model [--dtype float32]

Builds the policy as tools/lerobot_policy_server.py does (PreTrainedConfig.from_pretrained, then from_pretrained(config=cfg)), applies the
freezing the checkpoint's config asks for (train_expert_only), and prints the dtype of every parameter with requires_grad, by count of
elements (the one-liner of arXiv 2610.31859: {p.dtype for p in model.parameters() if p.requires_grad}). Descriptive; scores nothing.
One FAIL line, exit 1, on a missing checkpoint or a failure to build the policy.
"""
import argparse
import collections
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default=None, help="set config.dtype before building")
    parser.add_argument("--fp32-expert", action="store_true", help="apply tools/smolvla_fp32_expert.py first")
    args = parser.parse_args(argv)
    try:
        import torch
        if args.fp32_expert:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
            import smolvla_fp32_expert
            smolvla_fp32_expert.apply()
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class

        if not (args.checkpoint / "config.json").is_file():
            raise FileNotFoundError(f"{args.checkpoint} has no config.json")
        cfg = PreTrainedConfig.from_pretrained(str(args.checkpoint))
        cfg.device = "cpu"
        if args.dtype is not None:
            cfg.dtype = getattr(torch, args.dtype)
        policy = get_policy_class(cfg.type).from_pretrained(str(args.checkpoint), config=cfg)
        policy.train()                      # the policy's own train() applies its freezing (freeze_vision_encoder, train_expert_only)
        elements = collections.Counter()
        for _, parameter in policy.named_parameters():
            if parameter.requires_grad:
                elements[str(parameter.dtype)] += parameter.numel()
    except Exception as error:  # noqa: BLE001  one line, never a traceback
        print("FAIL: " + " ".join(f"{type(error).__name__}: {error}".splitlines())[:300], file=sys.stderr)
        return 1
    print(f"config.dtype={args.dtype} fp32_expert={args.fp32_expert}: trainable parameters by dtype (elements): {dict(elements)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
