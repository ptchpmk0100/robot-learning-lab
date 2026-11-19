"""H1: a trained PPO folder (policy.pt, written by `rll.train_reach`) as a policy the foundation's scorer runs. The network's
mean action is used (no sampling), so a score repeats."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rll.ppo import ActorCritic
from rll.reach_gym import ACT_SIZE, OBS_SIZE, DeltaPolicy


def load_reach_policy(folder) -> DeltaPolicy:
    net = ActorCritic(OBS_SIZE, ACT_SIZE)
    net.load_state_dict(torch.load(Path(folder) / "policy.pt"))
    net.eval()

    def act(features: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net.mean(torch.as_tensor(features, dtype=torch.float32)).numpy().astype(float)

    return DeltaPolicy(act)
