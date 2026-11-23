"""L1 diagnostic: does contact softness below 1 change the grasp at all?

    env -u PYTHONPATH uv run python scripts/physics_softness_effect.py

For each softness (at the frozen 10 substeps and at 20) it runs the foundation expert on one development v2 seed up to the
step where the grip has closed, and prints the deepest gripper-cube penetration (metres, from MuJoCo's contact distance) and
the contact solref the model carries. MuJoCo raises a contact time constant to at least two timesteps (flag REFSAFE); at the
frozen 5 ms that is 0.01, the value the gripper geoms start at, so a softness under 1 should change nothing there.
Exits 0 after printing; it asserts nothing, it is the README's source for the sentence about softness under 1.
"""
from __future__ import annotations

import mujoco
import numpy as np
from teleop_il.expert import ExpertPolicy

from rll.condition import Condition
from rll.condition_env import ConditionEnv
from rll.seeds import DEV_V2

SEED, STEPS = DEV_V2[0], 110


def deepest_penetration(softness: float, substeps: int) -> tuple[float, tuple]:
    env = ConditionEnv(Condition("probe", softness=(softness, softness), substeps=(substeps, substeps)))
    obs, policy = env.reset(SEED), ExpertPolicy()
    cube = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    deepest = 0.0
    for _ in range(STEPS):
        obs = env.step(policy(obs))
        for c in env.data.contact[:env.data.ncon]:
            if cube in (c.geom1, c.geom2) and 0 <= min(c.geom1, c.geom2) and "floor" not in (
                    mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1),
                    mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)):
                deepest = min(deepest, float(c.dist))
    grip = np.flatnonzero(env.model.geom_priority > env.model.geom_priority[cube])
    return -deepest, tuple(np.unique(env.model.geom_solref[grip, 0]).round(6))


if __name__ == "__main__":
    for substeps in (10, 20):
        for softness in (0.5, 1.0, 2.0, 3.0):
            depth, solref = deepest_penetration(softness, substeps)
            print(f"substeps {substeps:2d}  softness {softness:3.1f}  gripper solref {solref}  deepest gripper-cube penetration {depth * 1000:.4f} mm")
