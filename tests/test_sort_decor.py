import mujoco
import numpy as np
import pytest

from rll.sort_decor import FLOOR_Z, add_research_lab


def test_research_lab_adds_fixed_benches_arms_screens_and_lights():
    """Lab scenery has fixed geometry and materials, with no randomized axis or range to vary."""
    spec = mujoco.MjSpec()
    add_research_lab(spec)
    model = spec.compile()

    floor = model.geom("decor_floor")
    assert (floor.pos[2] + floor.size[2]).item() == pytest.approx(FLOOR_Z)
    assert FLOOR_Z < 0
    bench = model.geom("decor_cell_top")
    assert FLOOR_Z < (bench.pos[2] + bench.size[2]).item() < 0
    assert model.geom("decor_back_a_arm_upper").type.item() == mujoco.mjtGeom.mjGEOM_CAPSULE
    assert model.geom("decor_chair_0_seat").type.item() == mujoco.mjtGeom.mjGEOM_CYLINDER
    screen = model.geom("decor_screen_0")
    lamp = model.geom("decor_strip_light_0")
    assert model.mat_emission[lamp.matid.item()] > model.mat_emission[screen.matid.item()] > 0


def test_scenery_is_muted_and_never_takes_part_in_collision_detection():
    spec = mujoco.MjSpec()
    probe = spec.worldbody.add_body(name="probe", pos=[0.12, 0.0, -0.02])
    probe.add_freejoint()
    probe.add_geom(name="probe", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0])
    add_research_lab(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    decor = [geom_id for geom_id in range(model.ngeom) if model.geom(geom_id).name.startswith("decor_")]
    assert decor
    assert np.all(model.geom_contype[decor] == 0)
    assert np.all(model.geom_conaffinity[decor] == 0)
    assert np.all(model.geom_matid[decor] >= 0)
    assert np.all(np.ptp(model.mat_rgba[model.geom_matid[decor], :3], axis=1) <= 0.20)
    assert data.ncon == 0


def test_a_spec_with_a_conflicting_scenery_name_cannot_compile():
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name="decor_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1, 1, 1])

    with pytest.raises(ValueError, match="decor_floor"):
        add_research_lab(spec)
        spec.compile()
