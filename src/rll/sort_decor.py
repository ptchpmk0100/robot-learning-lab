"""Scenery around the sorting cell: a workbench in a white research lab. Visual only, nothing here collides.

Colours stay muted on purpose: the pickable and distractor objects must remain the only saturated things in view."""
from __future__ import annotations

import mujoco

FLOOR_Z = -0.75                      # the lab floor, below the work surface at z = 0
_STEEL = (0.60, 0.62, 0.66, 1.0)
_BENCH = (0.82, 0.83, 0.85, 1.0)
_CONCRETE = (0.72, 0.73, 0.75, 1.0)     # light lab floor
_WALL = (0.93, 0.93, 0.93, 1.0)
_DADO = (0.82, 0.84, 0.87, 1.0)
_CARDBOARD = (0.84, 0.81, 0.76, 1.0)
_CRATE = (0.72, 0.75, 0.79, 1.0)
_GLASS = (0.86, 0.92, 0.97, 1.0)
_GLOW = 0.20                            # how much the room surfaces shine by themselves, so they read white, not grey


def add_factory_lab(spec: mujoco.MjSpec) -> None:
    world = spec.worldbody

    materials = {}

    def box(name, pos, half, rgba):
        if rgba not in materials:
            materials[rgba] = f"decor_material_{len(materials)}"
            spec.add_material(name=materials[rgba], rgba=rgba, emission=_GLOW, specular=0.0)
        world.add_geom(name=f"decor_{name}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=half, rgba=rgba,
                       material=materials[rgba], contype=0, conaffinity=0)

    # Workbench: a thick top under the cell's table plate, four legs, a lower shelf.
    box("bench_top", [0.12, 0.0, -0.036], [0.40, 0.34, 0.024], _BENCH)
    box("bench_edge", [0.12, -0.342, -0.036], [0.40, 0.004, 0.024], _STEEL)
    for i, (x, y) in enumerate(((-0.24, -0.30), (0.48, -0.30), (-0.24, 0.30), (0.48, 0.30))):
        box(f"bench_leg_{i}", [x, y, (FLOOR_Z - 0.06) / 2], [0.025, 0.025, (-0.06 - FLOOR_Z) / 2], _STEEL)
    box("bench_shelf", [0.12, 0.0, -0.52], [0.37, 0.31, 0.012], _STEEL)
    box("bench_crate_0", [-0.04, 0.0, -0.44], [0.13, 0.17, 0.068], _CRATE)
    box("bench_crate_1", [0.30, 0.02, -0.45], [0.11, 0.15, 0.058], _CARDBOARD)

    # Room: concrete floor with joints, back and side walls with a painted lower band, high windows.
    box("floor", [0.12, -0.55, FLOOR_Z - 0.02], [2.2, 2.2, 0.02], _CONCRETE)
    for i, x in enumerate((-1.2, -0.3, 0.6, 1.5)):
        box(f"floor_joint_x{i}", [x, 0.2, FLOOR_Z + 0.001], [0.006, 1.9, 0.001], _STEEL)
    for i, y in enumerate((-0.8, 0.1, 1.0)):
        box(f"floor_joint_y{i}", [0.12, y, FLOOR_Z + 0.001], [2.2, 0.006, 0.001], _STEEL)
    box("back_wall", [0.12, 1.55, 0.45], [2.2, 0.03, 1.2], _WALL)
    box("back_dado", [0.12, 1.515, -0.55], [2.2, 0.006, 0.20], _DADO)
    for side, x in (("left", -1.95), ("right", 2.19)):
        box(f"{side}_wall", [x, -0.55, 0.45], [0.03, 2.13, 1.2], _WALL)
        box(f"{side}_dado", [x - 0.036 if x > 0 else x + 0.036, -0.55, -0.55], [0.006, 2.13, 0.20], _DADO)
    for i, x in enumerate((-0.9, 0.12, 1.14)):
        box(f"window_{i}", [x, 1.515, 0.72], [0.38, 0.006, 0.17], _GLASS)
        box(f"window_bar_{i}", [x, 1.505, 0.72], [0.008, 0.004, 0.17], _STEEL)

    # Pallet shelving on one side of the back wall, a control cabinet on the other.
    for i, x in enumerate((-1.45, -0.65)):
        box(f"rack_post_{i}", [x, 1.30, -0.15], [0.02, 0.02, 0.60], _STEEL)
    for level, z in enumerate((-0.55, -0.15, 0.25)):
        box(f"rack_shelf_{level}", [-1.05, 1.30, z], [0.42, 0.17, 0.012], _STEEL)
        for j, x in enumerate((-1.27, -0.85)):
            box(f"rack_box_{level}_{j}", [x, 1.30, z + 0.11], [0.16, 0.13, 0.095],
                _CARDBOARD if (level + j) % 2 else _CRATE)
    # A second bench against the back wall and a stacked pallet, so the room reads as a workshop from the cell's cameras.
    box("far_bench_top", [0.12, 1.28, -0.16], [0.48, 0.20, 0.022], _BENCH)
    for i, x in enumerate((-0.32, 0.56)):
        box(f"far_bench_leg_{i}", [x, 1.28, -0.47], [0.025, 0.17, 0.29], _STEEL)
    for i, (x, hx, hz, colour) in enumerate(((-0.18, 0.12, 0.08, _CRATE), (0.14, 0.09, 0.06, _CARDBOARD),
                                             (0.42, 0.10, 0.10, _BENCH))):
        box(f"far_bench_item_{i}", [x, 1.30, -0.138 + hz], [hx, 0.13, hz], colour)
    box("pallet", [1.35, 0.55, FLOOR_Z + 0.04], [0.28, 0.24, 0.04], _CARDBOARD)
    box("pallet_load_0", [1.35, 0.55, FLOOR_Z + 0.22], [0.25, 0.21, 0.14], _CRATE)
    box("pallet_load_1", [1.30, 0.55, FLOOR_Z + 0.45], [0.18, 0.18, 0.09], _CARDBOARD)
    box("cabinet", [1.25, 1.34, -0.20], [0.30, 0.16, 0.55], _BENCH)
    box("cabinet_door", [1.25, 1.176, -0.18], [0.25, 0.004, 0.48], _STEEL)
    box("cabinet_panel", [1.25, 1.17, 0.12], [0.09, 0.003, 0.06], _GLASS)
