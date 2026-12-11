"""Scenery around the sorting cell: a robotics research lab (grey benches with dark bases, other arms, wall screens,
a dark band under the ceiling, strip lights). Visual only, nothing here collides.

Colours stay muted on purpose: the pickable and distractor objects must remain the only saturated things in view."""
from __future__ import annotations

import mujoco

FLOOR_Z = -0.75                      # the lab floor, below the work surface at z = 0
_TOP = (0.60, 0.61, 0.63, 1.0)       # bench tops
_BASE = (0.22, 0.23, 0.25, 1.0)      # bench bases, chairs, screen frames, upper wall band
_METAL = (0.66, 0.68, 0.70, 1.0)
_FLOOR = (0.74, 0.73, 0.70, 1.0)
_WALL = (0.90, 0.90, 0.89, 1.0)
_ARM = (0.88, 0.88, 0.87, 1.0)
_SCREEN = (0.36, 0.45, 0.55, 1.0)
_LAMP = (1.0, 1.0, 0.98, 1.0)


def add_research_lab(spec: mujoco.MjSpec) -> None:
    world = spec.worldbody
    materials = {}

    def material(rgba, glow):
        if (rgba, glow) not in materials:
            materials[rgba, glow] = f"decor_material_{len(materials)}"
            spec.add_material(name=materials[rgba, glow], rgba=rgba, emission=glow, specular=0.1)
        return materials[rgba, glow]

    def geom(name, kind, rgba, glow=0.12, **shape):
        world.add_geom(name=f"decor_{name}", type=kind, rgba=rgba, material=material(rgba, glow),
                       contype=0, conaffinity=0, **shape)

    def box(name, pos, half, rgba, glow=0.12):
        geom(name, mujoco.mjtGeom.mjGEOM_BOX, rgba, glow, pos=pos, size=half)

    def link(name, start, end, radius, rgba):
        geom(name, mujoco.mjtGeom.mjGEOM_CAPSULE, rgba, fromto=[*start, *end], size=[radius, 0, 0])

    def drum(name, pos, radius, half, rgba):
        geom(name, mujoco.mjtGeom.mjGEOM_CYLINDER, rgba, pos=pos, size=[radius, half, 0])

    def bench(name, x, y, hx, hy, top_z):
        """A grey top on a dark pedestal with two metal posts at each end."""
        box(f"{name}_top", [x, y, top_z - 0.022], [hx, hy, 0.022], _TOP)
        middle = (FLOOR_Z + top_z - 0.044) / 2
        half = (top_z - 0.044 - FLOOR_Z) / 2
        box(f"{name}_pedestal", [x, y, middle], [hx * 0.62, hy * 0.72, half], _BASE)
        for i, sx in enumerate((-1, 1)):
            for j, sy in enumerate((-1, 1)):
                box(f"{name}_post_{i}{j}", [x + sx * (hx - 0.04), y + sy * (hy - 0.04), middle], [0.018, 0.018, half], _METAL)

    def arm(name, x, y, z, lean):
        """A resting white arm, a silhouette only; `lean` is +1 or -1 for the side it reaches to."""
        shoulder = (x, y, z + 0.10)
        elbow = (x - 0.07 * lean, y, z + 0.30)
        wrist = (x + 0.10 * lean, y, z + 0.34)
        drum(f"{name}_base", [x, y, z + 0.035], 0.07, 0.035, _ARM)
        link(f"{name}_column", (x, y, z + 0.05), shoulder, 0.045, _ARM)
        link(f"{name}_upper", shoulder, elbow, 0.036, _ARM)
        link(f"{name}_fore", elbow, wrist, 0.028, _ARM)
        link(f"{name}_hand", wrist, (wrist[0] + 0.06 * lean, y, wrist[2] - 0.08), 0.020, _BASE)
        for i, joint in enumerate((shoulder, elbow, wrist)):
            geom(f"{name}_joint_{i}", mujoco.mjtGeom.mjGEOM_SPHERE, _METAL, pos=joint, size=[0.046 - 0.008 * i, 0, 0])

    # The bench the cell stands on.
    bench("cell", 0.12, 0.0, 0.42, 0.36, -0.012)

    # Neighbouring benches with their arms.
    for name, x, y, lean in (("back_a", -0.55, 1.05, 1), ("back_b", 0.62, 1.12, -1), ("side_r", 1.45, 0.05, -1),
                             ("side_l", -1.30, -0.05, 1)):
        bench(name, x, y, 0.36, 0.22, -0.10)
        arm(f"{name}_arm", x - 0.05 * lean, y, -0.10, lean)
        box(f"{name}_unit", [x + 0.24 * lean, y, -0.05], [0.07, 0.09, 0.05], _BASE)

    # Chairs pulled up to the side benches.
    for i, (x, y) in enumerate(((1.30, -0.62), (-1.12, 0.62))):
        drum(f"chair_{i}_seat", [x, y, -0.30], 0.13, 0.025, _BASE)
        box(f"chair_{i}_back", [x, y - 0.13 if y < 0 else y + 0.13, -0.12], [0.11, 0.018, 0.14], _BASE)
        drum(f"chair_{i}_post", [x, y, -0.53], 0.022, 0.21, _METAL)
        drum(f"chair_{i}_foot", [x, y, FLOOR_Z + 0.02], 0.15, 0.02, _BASE)

    # Room: light floor, white walls with a dark band high up, ceiling with strip lights.
    box("floor", [0.12, -0.55, FLOOR_Z - 0.02], [2.2, 2.2, 0.02], _FLOOR, glow=0.32)
    box("back_wall", [0.12, 1.55, 0.55], [2.2, 0.03, 1.30], _WALL, glow=0.22)
    box("back_band", [0.12, 1.515, 1.00], [2.2, 0.006, 0.20], _BASE)
    for side, x, inner in (("left", -1.95, -1.914), ("right", 2.19, 2.154)):
        box(f"{side}_wall", [x, -0.55, 0.55], [0.03, 2.13, 1.30], _WALL, glow=0.22)
        box(f"{side}_band", [inner, -0.55, 1.00], [0.006, 2.13, 0.20], _BASE)
    box("ceiling", [0.12, -0.55, 1.88], [2.2, 2.2, 0.02], _WALL, glow=0.22)
    for i, x in enumerate((-1.1, 0.12, 1.34)):
        box(f"strip_light_{i}", [x, -0.2, 1.855], [0.035, 1.5, 0.006], _LAMP, glow=1.0)

    # Wall screens and counter cabinets along the back and the sides.
    for i, x in enumerate((-1.15, 0.12, 1.39)):
        box(f"screen_{i}_frame", [x, 1.505, 0.30], [0.36, 0.008, 0.22], _BASE)
        box(f"screen_{i}", [x, 1.494, 0.30], [0.33, 0.004, 0.19], _SCREEN, glow=0.45)
    for i, x in enumerate((-1.30, -0.45, 0.40, 1.25)):
        box(f"counter_{i}", [x, 1.40, -0.47], [0.40, 0.12, 0.28], _METAL)
        box(f"counter_{i}_top", [x, 1.39, -0.175], [0.42, 0.14, 0.015], _BASE)
    for side, x in (("left", -1.89), ("right", 2.13)):
        box(f"{side}_screen_frame", [x, 0.25, 0.30], [0.012, 0.36, 0.22], _BASE)
        box(f"{side}_screen", [x - 0.014 if x > 0 else x + 0.014, 0.25, 0.30], [0.004, 0.33, 0.19], _SCREEN, glow=0.45)
