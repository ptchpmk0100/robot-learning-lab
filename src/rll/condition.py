"""A named stress condition: ranges per axis and a draw that is a pure function of the seed."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace

import numpy as np

_DRAW_STREAM = 0xC0D1       # keeps condition draws apart from the frozen environment's own use of the seed
N_ARM_JOINTS = 5            # the start pose moves the five arm joints, never the gripper

Range = tuple[float, float]


@dataclass(frozen=True)
class Draw:
    """What one seed picks inside a condition's ranges."""
    yaw_deg: float = 0.0
    half_edge: float = 0.02
    mass_scale: float = 1.0
    friction_scale: float = 1.0
    start_offset: tuple[float, ...] = (0.0,) * N_ARM_JOINTS
    push_step: int = 0                            # control step (counted from reset) at which the push lands
    push_angle: float = 0.0                       # horizontal direction of the push, radians from +x
    push_speed: float = 0.0                       # m/s given to the cube; 0 means no push
    obs_noise: float = 0.0                        # std in metres of the noise on each axis of the observed cube position
    obs_delay: int = 0                            # control steps the observed cube pose lags behind the true one
    substeps: int = 10                            # physics steps per 50 ms control step (10 = the foundation's 5 ms)
    solver_iters: int = 10                        # constraint solver iterations (10 = the foundation's)
    softness: float = 1.0                         # times the contact solref time constant of the cube and gripper geoms


@dataclass(frozen=True)
class Condition:
    name: str
    yaw_deg: Range = (0.0, 0.0)                  # cube turned about the vertical axis (default: not turned)
    half_edge: Range = (0.02, 0.02)              # cube half-edge in metres (default: the 4 cm cube)
    mass_scale: Range = (1.0, 1.0)               # times the mass the cube's size gives it
    friction_scale: Range = (1.0, 1.0)           # times the cube's sliding friction
    start_offset_rad: Range = (0.0, 0.0)         # added to each of the five arm joints at the home pose
    push_step: Range = field(default=(0, 0), metadata={"halves": False})   # when the push lands (a timing, not a strength)
    push_speed: Range = (0.0, 0.0)               # cube velocity in m/s (default: no push); the direction is always drawn
    obs_noise: Range = (0.0, 0.0)                # Gaussian noise (std, metres) on the observed cube position
    obs_delay: Range = (0, 0)                    # observation delay in control steps (whole steps; halving rounds down)
    substeps: Range = (10, 10)                   # physics steps per control step; the timestep is 50 ms / substeps
    solver_iters: Range = (10, 10)               # solver iterations; whole numbers, halving keeps them toward 10
    softness: Range = (1.0, 1.0)                 # contact softness scale (above 1 is softer)

    def draw(self, seed: int) -> Draw:
        """One value per axis, always in the same order and always consuming the stream, so changing the range of an axis
        never changes what an axis drawn before it draws for the same seed (the integer axes use a variable amount of the stream, so
        axes after one can move)."""
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), _DRAW_STREAM]))
        return Draw(
            yaw_deg=float(rng.uniform(*self.yaw_deg)),
            half_edge=float(rng.uniform(*self.half_edge)),
            mass_scale=float(rng.uniform(*self.mass_scale)),
            friction_scale=float(rng.uniform(*self.friction_scale)),
            start_offset=tuple(float(v) for v in rng.uniform(*self.start_offset_rad, size=N_ARM_JOINTS)),
            push_step=int(rng.integers(int(self.push_step[0]), int(self.push_step[1]) + 1)),
            push_angle=float(rng.uniform(0.0, 2 * np.pi)),
            push_speed=float(rng.uniform(*self.push_speed)),
            obs_noise=float(rng.uniform(*self.obs_noise)),
            obs_delay=int(rng.integers(int(self.obs_delay[0]), int(self.obs_delay[1]) + 1)),
            # the physics axes are drawn last, so the draws of every earlier axis stay what they were
            substeps=int(rng.integers(math.ceil(self.substeps[0]), math.floor(self.substeps[1]) + 1)),
            solver_iters=int(rng.integers(math.ceil(self.solver_iters[0]), math.floor(self.solver_iters[1]) + 1)),
            softness=float(rng.uniform(*self.softness)),
        )

    def halved(self) -> Condition:
        """Every range at half its distance from the default (the fixed rule that makes a condition easier)."""
        return self.scaled(0.5)

    def scaled(self, strength: float) -> Condition:
        """Every range at `strength` times its distance from the default (the rule of `halved` at any strength); an
        axis marked as not halving (a timing) keeps its range."""
        changes = {}
        for f in fields(self):
            if f.name == "name" or not f.metadata.get("halves", True):
                continue
            default = f.default[0]
            lo, hi = getattr(self, f.name)
            changes[f.name] = (default + (lo - default) * strength, default + (hi - default) * strength)
        return replace(self, **changes)

    def raised(self, factor: float) -> Condition:
        """The push speed times `factor` (the rule that makes a push harder; nothing else changes)."""
        lo, hi = self.push_speed
        return replace(self, push_speed=(lo * factor, hi * factor))

    def changed_axes(self) -> dict[str, Range]:
        """The axes whose range differs from the default (what a table or a result file needs to show)."""
        return {f.name: getattr(self, f.name) for f in fields(self)
                if f.name != "name" and getattr(self, f.name) != f.default}

    @property
    def pushes(self) -> bool:
        return self.push_speed != (0.0, 0.0)

    @property
    def corrupts_observation(self) -> bool:
        return self.obs_noise != (0.0, 0.0) or self.obs_delay != (0, 0)

    @property
    def changes_the_model(self) -> bool:
        return any(a in self.changed_axes() for a in ("half_edge", "mass_scale", "friction_scale", "substeps",
                                                      "solver_iters", "softness"))


STANDARD = Condition("standard")
TURNED = Condition("turned", yaw_deg=(-45.0, 45.0))
SIZE = Condition("size", half_edge=(0.015, 0.025))
HEAVY_SLIPPERY = Condition("heavy_slippery", mass_scale=(0.5, 3.0), friction_scale=(0.5, 1.5))
START_POSE = Condition("start_pose", start_offset_rad=(-0.2, 0.2))
PUSH = Condition("push", push_step=(20, 60), push_speed=(0.2, 0.2))
NOISE = Condition("noise", obs_noise=(0.01, 0.01))
DELAY = Condition("delay", obs_delay=(2, 2))
PHYSICS_TIMESTEP = Condition("physics_timestep", substeps=(5, 20))             # 10 ms down to 2.5 ms
PHYSICS_SOLVER = Condition("physics_solver", solver_iters=(3, 10))
PHYSICS_SOFTNESS = Condition("physics_softness", softness=(0.5, 3.0))
PHYSICS = Condition("physics", substeps=(5, 20), solver_iters=(3, 10), softness=(0.5, 3.0))
