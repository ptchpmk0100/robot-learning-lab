"""Writes a small ACT checkpoint with random weights, for the harness tests: `python tests/make_tiny_checkpoint.py OUT_DIR`.
Run it in the LeRobot environment (`env -u PYTHONPATH uv run --project tools/lerobot_check python ...`). The weights are
untrained; the checkpoint exists to test the path from a LeRobot folder to six joint targets, not a policy's quality. The
normalisation statistics are made up (mean 0, std 1) so the test needs no dataset. `--sort` writes the sorting task's two
240x320 cameras (front, wrist) instead of the one 96x128 policy camera."""
import sys

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

out = sys.argv[1]
cameras, size = (("front", "wrist"), (3, 240, 320)) if "--sort" in sys.argv[2:] else (("policy",), (3, 96, 128))
images = [f"observation.images.{name}" for name in cameras]
torch.manual_seed(0)
cfg = ACTConfig(
    input_features={"observation.state": PolicyFeature(FeatureType.STATE, (6,)),
                    **{key: PolicyFeature(FeatureType.VISUAL, size) for key in images}},
    output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
    device="cpu", chunk_size=5, n_action_steps=5, dim_model=32, n_heads=2, dim_feedforward=64, n_encoder_layers=1,
    n_decoder_layers=1, use_vae=False, pretrained_backbone_weights=None, push_to_hub=False)
stats = {"observation.state": {"mean": torch.zeros(6), "std": torch.ones(6)},
         **{key: {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)} for key in images},
         "action": {"mean": torch.zeros(6), "std": torch.ones(6)}}
policy = ACTPolicy(cfg)
policy.save_pretrained(out)
pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
pre.save_pretrained(out)
post.save_pretrained(out)
print("saved", out)
