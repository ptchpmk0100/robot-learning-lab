"""A named stress condition: ranges per axis and a draw that is a pure function of the seed."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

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


@dataclass(frozen=True)
class Condition:
    name: str
    yaw_deg: Range = (0.0, 0.0)                  # cube turned about the vertical axis (default: not turned)
    half_edge: Range = (0.02, 0.02)              # cube half-edge in metres (default: the 4 cm cube)
    mass_scale: Range = (1.0, 1.0)               # times the mass the cube's size gives it
    friction_scale: Range = (1.0, 1.0)           # times the cube's sliding friction
    start_offset_rad: Range = (0.0, 0.0)         # added to each of the five arm joints at the home pose

    def draw(self, seed: int) -> Draw:
        """One value per axis, always in the same order and always consuming the stream, so changing one axis's range
        never changes what another axis draws for the same seed."""
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), _DRAW_STREAM]))
        return Draw(
            yaw_deg=float(rng.uniform(*self.yaw_deg)),
            half_edge=float(rng.uniform(*self.half_edge)),
            mass_scale=float(rng.uniform(*self.mass_scale)),
            friction_scale=float(rng.uniform(*self.friction_scale)),
            start_offset=tuple(float(v) for v in rng.uniform(*self.start_offset_rad, size=N_ARM_JOINTS)),
        )

    def halved(self) -> Condition:
        """Every range at half its distance from the default (the fixed rule that makes a condition easier)."""
        changes = {}
        for f in fields(self):
            if f.name == "name":
                continue
            default = f.default[0]
            lo, hi = getattr(self, f.name)
            changes[f.name] = (default + (lo - default) / 2, default + (hi - default) / 2)
        return replace(self, **changes)

    def changed_axes(self) -> dict[str, Range]:
        """The axes whose range differs from the default (what a table or a result file needs to show)."""
        return {f.name: getattr(self, f.name) for f in fields(self)
                if f.name != "name" and getattr(self, f.name) != f.default}

    @property
    def changes_the_model(self) -> bool:
        return any(a in self.changed_axes() for a in ("half_edge", "mass_scale", "friction_scale"))


STANDARD = Condition("standard")
TURNED = Condition("turned", yaw_deg=(-45.0, 45.0))
SIZE = Condition("size", half_edge=(0.015, 0.025))
HEAVY_SLIPPERY = Condition("heavy_slippery", mass_scale=(0.5, 3.0), friction_scale=(0.5, 1.5))
START_POSE = Condition("start_pose", start_offset_rad=(-0.2, 0.2))
