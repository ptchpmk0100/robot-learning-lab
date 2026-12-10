"""Parity checks for the generated SO-101 URDF."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_so101_urdf.py"
URDF = ROOT / "ros2" / "rll_description" / "urdf" / "so101.urdf"
MJCF = (
    ROOT
    / "vendor"
    / "teleop-il"
    / "assets"
    / "mujoco_menagerie"
    / "robotstudio_so101"
    / "so101.xml"
)
JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def _generator_module():
    spec = importlib.util.spec_from_file_location("make_so101_urdf", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _numbers(element: ET.Element | None, attribute: str, default: str) -> np.ndarray:
    text = default if element is None else element.get(attribute, default)
    return np.fromstring(text, sep=" ")


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    cross = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def _urdf_fk(path: Path, positions: dict[str, float], target: str = "gripperframe") -> np.ndarray:
    root = ET.parse(path).getroot()
    by_child = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
    chain = []
    link = target
    while link in by_child:
        joint = by_child[link]
        chain.append(joint)
        link = joint.find("parent").get("link")

    result = np.eye(4)
    for joint in reversed(chain):
        origin = joint.find("origin")
        xyz = _numbers(origin, "xyz", "0 0 0")
        rpy = _numbers(origin, "rpy", "0 0 0")
        result = result @ _transform(_rpy_matrix(rpy), xyz)
        if joint.get("type") != "fixed":
            axis = _numbers(joint.find("axis"), "xyz", "1 0 0")
            result = result @ _transform(
                _axis_angle(axis, positions[joint.get("name")]), np.zeros(3)
            )
    return result


def _rotation_error(left: np.ndarray, right: np.ndarray) -> float:
    relative = left.T @ right
    sine = np.linalg.norm(
        [relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0], relative[1, 0] - relative[0, 1]]
    ) / 2.0
    cosine = (np.trace(relative) - 1.0) / 2.0
    return math.atan2(sine, cosine)


def _mujoco_model_and_joints():
    model = mujoco.MjModel.from_xml_path(str(MJCF))
    joint_ids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_NAMES]
    )
    return model, joint_ids


def _assert_fk_parity(path: Path) -> None:
    model, joint_ids = _mujoco_model_and_joints()
    data = mujoco.MjData(model)
    qpos_addresses = model.jnt_qposadr[joint_ids]
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    rng = np.random.default_rng(101)

    for values in rng.uniform(model.jnt_range[joint_ids, 0], model.jnt_range[joint_ids, 1], size=(200, 6)):
        data.qpos[qpos_addresses] = values
        mujoco.mj_kinematics(model, data)
        actual = _urdf_fk(path, dict(zip(JOINT_NAMES, values, strict=True)))
        np.testing.assert_allclose(actual[:3, 3], data.site_xpos[site_id], atol=1e-6, rtol=0.0)
        assert _rotation_error(actual[:3, :3], data.site_xmat[site_id].reshape(3, 3)) <= 1e-6


def test_urdf_forward_kinematics_matches_mujoco_at_200_joint_states() -> None:
    _assert_fk_parity(URDF)


def test_urdf_joint_limits_match_mujoco() -> None:
    model, joint_ids = _mujoco_model_and_joints()
    root = ET.parse(URDF).getroot()
    urdf_joints = {joint.get("name"): joint for joint in root.findall("joint")}
    actual = np.array(
        [
            [float(urdf_joints[name].find("limit").get(bound)) for bound in ("lower", "upper")]
            for name in JOINT_NAMES
        ]
    )
    np.testing.assert_allclose(actual, model.jnt_range[joint_ids], atol=1e-9, rtol=0.0)


def test_one_millimetre_link_origin_error_is_detected(tmp_path: Path) -> None:
    root = ET.parse(URDF).getroot()
    origin = root.find("./joint[@name='elbow_flex']/origin")
    xyz = _numbers(origin, "xyz", "0 0 0")
    xyz[0] += 0.001
    origin.set("xyz", " ".join(f"{value:.17g}" for value in xyz))
    perturbed = tmp_path / "perturbed.urdf"
    ET.ElementTree(root).write(perturbed, encoding="unicode")

    with pytest.raises(AssertionError):
        _assert_fk_parity(perturbed)


def test_check_reports_malformed_urdf_without_traceback(tmp_path: Path) -> None:
    malformed = tmp_path / "malformed.urdf"
    malformed.write_text("<robot><broken></robot>\n")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "check", str(malformed)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 1
    assert "FAIL" in result.stdout
    assert "Traceback" not in result.stdout + result.stderr


def test_committed_urdf_is_current_and_generation_is_deterministic() -> None:
    generator = _generator_module()
    expected = generator.generate_urdf()
    assert URDF.read_bytes() == expected
    assert generator._write() == 0
    written_once = URDF.read_bytes()
    assert generator._write() == 0
    assert URDF.read_bytes() == written_once == expected


def test_ros2_control_declares_all_six_position_controlled_joints() -> None:
    root = ET.parse(URDF).getroot()
    control = root.find("ros2_control")
    assert control.find("hardware/plugin").text == "rll_control/MujocoSystem"
    joints = {joint.get("name"): joint for joint in control.findall("joint")}
    assert tuple(joints) == JOINT_NAMES
    for joint in joints.values():
        assert [interface.get("name") for interface in joint.findall("command_interface")] == ["position"]
        assert [interface.get("name") for interface in joint.findall("state_interface")] == [
            "position",
            "velocity",
        ]
