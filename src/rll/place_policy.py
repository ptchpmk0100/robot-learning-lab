"""What a place policy sees and how it is run (G1). The observation is the foundation's 6 cube-relative values plus 3 more:
the gripper frame minus the place point, the point the gripper must reach to put a held cube's centre on the target (the
same grasp offset as at the pick, turned with the pan joint). The target arrives as state, as the cube pose did before E1.
Labels are the foundation's: the moves the arm achieved over the next 20 steps and the closed flag."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from teleop_il import policy_v2 as pv
from teleop_il.expert import GRASP_Z, grasp_point

OBS_SIZE = 9


def place_features(joint_pos, cube_pose, target_xy, ee) -> np.ndarray:
    target = np.array([float(target_xy[0]), float(target_xy[1]), 0.0])
    return np.r_[pv.features(joint_pos, cube_pose, ee), np.asarray(ee, float) - grasp_point(target, z=GRASP_Z)].astype(np.float32)


def episode_features(e) -> np.ndarray:
    """(T, 9) for a recorded place episode; the target is in its start state (`PlaceEnv.snapshot`)."""
    joints, path = pv._arm_rows(e), pv._path(e)
    target = np.asarray(e.initial_state["target"], float)
    return np.array([place_features(joints[t], e.cube_pose[t], target, path[t]) for t in range(e.steps)], np.float32)


episode_labels = pv.episode_labels


def place_policy(actions_fn, m: float = pv.ENSEMBLE_M, execute="ensemble") -> pv.PolicyV2:
    """The foundation's harness policy (chunk blending, hysteresis, controller) reading the 9 place features."""
    return pv.PolicyV2(actions_fn, m=m, execute=execute,
                       observe=lambda obs, joints, ee: (place_features(joints, obs["cube_pose"], obs["target_xy"], ee)[None],))


def load_place_policy(folder) -> pv.PolicyV2:
    """A policy folder written by `rll.train_place` (policy.pt and run.json), run with the PyTorch weights: ONNX export is
    not part of G1."""
    import torch

    from rll import designs
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text())
    n = run["obs_size"]
    model = designs._DESIGNS[run["design"]].build(np.zeros(n), np.ones(n), np.zeros(3), np.ones(3), run["chunk"],
                                                  run["width"] or designs._DESIGNS[run["design"]].default_width)
    model.load_state_dict(torch.load(folder / "policy.pt"))
    model.eval()
    return place_policy(lambda x: pv.torch_actions(model, x), m=run["m"], execute=run["execute"])
