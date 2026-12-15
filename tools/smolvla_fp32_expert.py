"""Train SmolVLA with its action expert in fp32 instead of LeRobot's default bf16 (arXiv 2610.31859, "one-line change").

LeRobot builds SmolVLA's trained action expert (`lm_expert`) in bf16, where AdamW rounds away updates under 1/512 of a weight.
`apply()` wraps SmolVLMWithExpertModel.__init__ so the expert is cast to fp32 right after it is built (config.dtype=float32 does NOT do
this: scripts/check_trainable_dtypes.py shows the same bf16 count with and without it). The attention code already casts hidden states to
each layer's own weight dtype, so mixed dtypes run.

    env -u PYTHONPATH uv run --project tools/lerobot_check python tools/smolvla_fp32_expert.py <the same arguments as lerobot_train>

runs lerobot.scripts.lerobot_train after the patch. Importing this module patches nothing; only apply() does.
"""
import runpy
import sys


def apply() -> None:
    from lerobot.policies.smolvla import smolvlm_with_expert as module

    cls = module.SmolVLMWithExpertModel
    if getattr(cls, "_fp32_expert_patched", False):
        return
    original = cls.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.lm_expert.float()

    cls.__init__ = init
    cls._fp32_expert_patched = True


def main() -> int:
    apply()
    runpy.run_module("lerobot.scripts.lerobot_train", run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
