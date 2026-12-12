"""Measure penetration from a small set of simulator contact records."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

from rll.seeds import SORT_TUNE_SEEDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import physics_softness_effect


def test_depth_ignores_floor_and_unrelated_contacts(monkeypatch):
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
            <geom name="floor" type="plane" size="1 1 1"/>
            <geom name="cube" type="box" size=".01 .01 .01"/>
            <geom name="finger" type="sphere" size=".01" priority="1" solref=".02 1"/>
        </worldbody></mujoco>
    """)
    contacts = [
        SimpleNamespace(geom1=0, geom2=1, dist=-0.08),
        SimpleNamespace(geom1=0, geom2=2, dist=-0.04),
        SimpleNamespace(geom1=2, geom2=1, dist=-0.004),
        SimpleNamespace(geom1=1, geom2=2, dist=-0.002),
    ]
    env = SimpleNamespace(
        model=model,
        data=SimpleNamespace(ncon=len(contacts), contact=contacts),
        reset=Mock(),
        step=Mock(),
    )
    make_env = Mock(return_value=env)
    monkeypatch.setattr(physics_softness_effect, "ConditionEnv", make_env)
    monkeypatch.setattr(physics_softness_effect, "ExpertPolicy", Mock)
    monkeypatch.setattr(physics_softness_effect, "SEED", SORT_TUNE_SEEDS[0])
    monkeypatch.setattr(physics_softness_effect, "STEPS", 1)

    depth, solref = physics_softness_effect.deepest_penetration(2.0, 20)

    assert depth == pytest.approx(0.004)
    np.testing.assert_array_equal(solref, [0.02])
    condition = make_env.call_args.args[0]
    assert condition.softness == (2.0, 2.0)
    assert condition.substeps == (20, 20)
