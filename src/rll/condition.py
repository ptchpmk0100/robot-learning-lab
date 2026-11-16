"""A named stress condition: ranges per axis and a draw that is a pure function of the seed."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

_DRAW_STREAM = 0xC0D1       # keeps condition draws apart from the frozen environment's own use of the seed


@dataclass(frozen=True)
class Draw:
    """What one seed picks inside a condition's ranges."""
    yaw_deg: float = 0.0


@dataclass(frozen=True)
class Condition:
    name: str
    yaw_deg: tuple[float, float] = (0.0, 0.0)        # cube turned about the vertical axis; default is upright, no turn

    def draw(self, seed: int) -> Draw:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), _DRAW_STREAM]))
        lo, hi = self.yaw_deg
        return Draw(yaw_deg=float(rng.uniform(lo, hi)))

    def halved(self) -> Condition:
        """Every range at half its distance from the default (the fixed rule that makes a condition easier)."""
        lo, hi = self.yaw_deg
        return replace(self, yaw_deg=(lo / 2, hi / 2))


STANDARD = Condition("standard")
TURNED = Condition("turned", yaw_deg=(-45.0, 45.0))
