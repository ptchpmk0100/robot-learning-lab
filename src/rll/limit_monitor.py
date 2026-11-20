"""J1: the check that the limits held, read from simulator state only (joint positions, the gripper frame's real position,
the arm's real speed). It takes the limit values from `rll.limits` and shares no logic with the filter that enforces them;
the joint range comes from the model's own joint ranges, not from the actuator range the filter uses. Zero tolerance for speed and workspace; the joint range allows `limits.joint_tolerance` (MuJoCo's limits are soft)."""
from __future__ import annotations

import mujoco
import numpy as np
from teleop_il.env import ARM_JOINTS, CONTROL_DT

from rll.limits import N_ARM, Limits


class MonitoredEnv:
    """Wraps an environment (reset / step / success / ...) and records, per episode, the control steps on which the arm's
    state was past a joint range, faster than the speed limit, or the gripper frame outside the box, with the worst excess."""

    def __init__(self, env, limits: Limits) -> None:
        self._env = env
        self._limits = limits
        ids = [mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in ARM_JOINTS]
        self._range = env.model.jnt_range[ids].copy()
        self.episodes: list[dict] = []
        self._previous = None

    def __getattr__(self, name):                       # everything the harness or a test needs from the real environment
        if name == "_env":
            raise AttributeError(name)
        return getattr(self._env, name)

    def reset(self, seed: int) -> dict:
        obs = self._env.reset(seed)
        self.episodes.append({"seed": int(seed), "steps": 0, "joint": 0, "speed": 0, "workspace": 0,
                              "joint_max": 0.0, "speed_max": 0.0, "workspace_max": 0.0})
        self._previous = np.asarray(obs["joint_pos"], float).copy()
        self._check(obs, speed=False)
        return obs

    def step(self, action) -> dict:
        obs = self._env.step(action)
        self.episodes[-1]["steps"] += 1
        self._check(obs, speed=True)
        return obs

    def _check(self, obs, speed: bool) -> None:
        ep, lim = self.episodes[-1], self._limits
        q = np.asarray(obs["joint_pos"], float)
        excess = float(np.max(np.maximum(self._range[:, 0] - q, q - self._range[:, 1])))
        ep["joint_max"] = max(ep["joint_max"], excess)
        ep["joint"] += int(excess > lim.joint_tolerance)
        p = self._env.ee_position()
        out = float(np.max(np.maximum(np.array(lim.box_low) - p, p - np.array(lim.box_high))))
        ep["workspace_max"] = max(ep["workspace_max"], out)
        ep["workspace"] += int(out > 0.0)
        if speed:
            fastest = float(np.max(np.abs(q[:N_ARM] - self._previous[:N_ARM]))) / CONTROL_DT
            ep["speed_max"] = max(ep["speed_max"], fastest)
            ep["speed"] += int(fastest > lim.arm_speed)
        self._previous = q.copy()

    def violations(self) -> dict:
        """Totals over every episode so far: control steps, steps past each limit, and episodes with any violation."""
        eps = self.episodes
        return {"steps": sum(e["steps"] for e in eps), "joint": sum(e["joint"] for e in eps),
                "speed": sum(e["speed"] for e in eps), "workspace": sum(e["workspace"] for e in eps),
                "seeds": sum(1 for e in eps if e["joint"] or e["speed"] or e["workspace"])}
