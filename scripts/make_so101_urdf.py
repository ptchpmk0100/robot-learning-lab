"""Generate and verify the SO-101 URDF from the frozen MuJoCo model.

Commands::

    env -u PYTHONPATH uv run python scripts/make_so101_urdf.py write
    env -u PYTHONPATH uv run python scripts/make_so101_urdf.py check [URDF]
"""

from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MJCF = (
    ROOT
    / "vendor"
    / "teleop-il"
    / "assets"
    / "mujoco_menagerie"
    / "robotstudio_so101"
    / "so101.xml"
)
URDF = ROOT / "ros2" / "rll_description" / "urdf" / "so101.urdf"
JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


class GenerationError(RuntimeError):
    """The source model cannot be represented by this URDF generator."""


def _values(text: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    return default if text is None else tuple(float(value) for value in text.split())


def _format(values: tuple[float, ...]) -> str:
    return " ".join("0" if abs(value) < 5e-17 else f"{value:.17g}" for value in values)


def _quaternion_to_rpy(quaternion: tuple[float, ...]) -> tuple[float, float, float]:
    w, x, y, z = quaternion
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0.0:
        raise GenerationError("zero-length body quaternion")
    w, x, y, z = (value / norm for value in (w, x, y, z))
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    pitch = math.asin(max(-1.0, min(1.0, -r20)))
    if abs(abs(r20) - 1.0) < 1e-12:
        yaw = 0.0
        roll = math.atan2(r01, r02) if r20 < 0.0 else math.atan2(-r01, -r02)
    else:
        roll = math.atan2(r21, r22)
        yaw = math.atan2(r10, r00)
    return roll, pitch, yaw


def _origin(parent: ET.Element, source: ET.Element) -> None:
    xyz = _values(source.get("pos"), (0.0, 0.0, 0.0))
    quaternion = _values(source.get("quat"), (1.0, 0.0, 0.0, 0.0))
    ET.SubElement(parent, "origin", xyz=_format(xyz), rpy=_format(_quaternion_to_rpy(quaternion)))


def _add_link(robot: ET.Element, name: str) -> None:
    ET.SubElement(robot, "link", name=name)


def _add_moving_body(
    robot: ET.Element,
    body: ET.Element,
    parent_link: str,
    found: list[str],
) -> None:
    joints = body.findall("joint")
    if len(joints) > 1:
        raise GenerationError(f"body {body.get('name')!r} has more than one joint")

    link_name = body.get("name")
    if not link_name:
        raise GenerationError("every body in the robot chain must have a name")

    next_parent = parent_link
    if joints:
        source_joint = joints[0]
        name = source_joint.get("name")
        if source_joint.get("type", "hinge") != "hinge":
            raise GenerationError(f"joint {name!r} is not a hinge")
        if _values(source_joint.get("pos"), (0.0, 0.0, 0.0)) != (0.0, 0.0, 0.0):
            raise GenerationError(f"joint {name!r} has a nonzero position")
        joint_range = source_joint.get("range")
        if not name or not joint_range:
            raise GenerationError(f"joint on body {link_name!r} lacks a name or range")

        _add_link(robot, link_name)
        joint = ET.SubElement(robot, "joint", name=name, type="revolute")
        ET.SubElement(joint, "parent", link=parent_link)
        ET.SubElement(joint, "child", link=link_name)
        _origin(joint, body)
        ET.SubElement(joint, "axis", xyz=_format(_values(source_joint.get("axis"), (0.0, 0.0, 1.0))))
        lower, upper = _values(joint_range, ())
        ET.SubElement(
            joint,
            "limit",
            lower=_format((lower,)),
            upper=_format((upper,)),
            effort="2.94",
            velocity="0",
        )
        found.append(name)
        next_parent = link_name
    elif body.findall("body"):
        raise GenerationError(f"fixed intermediate body {link_name!r} is not supported")

    site = body.find("site[@name='gripperframe']")
    if site is not None:
        _add_link(robot, "gripperframe")
        fixed = ET.SubElement(robot, "joint", name="gripperframe_fixed", type="fixed")
        ET.SubElement(fixed, "parent", link=next_parent)
        ET.SubElement(fixed, "child", link="gripperframe")
        _origin(fixed, site)

    for child in body.findall("body"):
        if child.findall("joint") or child.findall("body"):
            _add_moving_body(robot, child, next_parent, found)


def generate_urdf() -> bytes:
    """Return deterministic URDF bytes derived from the frozen SO-101 MJCF."""
    source = ET.parse(MJCF).getroot()
    if source.find("tendon") is not None:
        raise GenerationError("the source model contains a tendon")
    base = source.find("worldbody/body")
    if base is None or base.get("name") != "base" or base.findall("joint"):
        raise GenerationError("expected one fixed root body named 'base'")

    robot = ET.Element("robot", name="so101")
    robot.append(ET.Comment("Generated by scripts/make_so101_urdf.py; do not edit by hand."))
    _add_link(robot, "base")
    found: list[str] = []
    for body in base.findall("body"):
        _add_moving_body(robot, body, "base", found)
    if tuple(found) != JOINT_NAMES:
        raise GenerationError(f"expected joints {JOINT_NAMES}, found {tuple(found)}")

    control = ET.SubElement(robot, "ros2_control", name="SO101System", type="system")
    hardware = ET.SubElement(control, "hardware")
    ET.SubElement(hardware, "plugin").text = "rll_control/MujocoSystem"
    for name in JOINT_NAMES:
        joint = ET.SubElement(control, "joint", name=name)
        ET.SubElement(joint, "command_interface", name="position")
        ET.SubElement(joint, "state_interface", name="position")
        ET.SubElement(joint, "state_interface", name="velocity")

    ET.indent(robot, space="  ")
    return ET.tostring(robot, encoding="utf-8", xml_declaration=True, short_empty_elements=True) + b"\n"


def _write() -> int:
    URDF.parent.mkdir(parents=True, exist_ok=True)
    URDF.write_bytes(generate_urdf())
    print(f"PASS: wrote {URDF.relative_to(ROOT)}")
    return 0


def _check(path: Path) -> int:
    try:
        actual = path.read_bytes()
        ET.fromstring(actual)
        expected = generate_urdf()
        if actual != expected:
            raise GenerationError("file differs from generated SO-101 URDF")
    except (GenerationError, ET.ParseError, OSError, ValueError) as error:
        print(f"FAIL: {path}: {error}")
        return 1
    print(f"PASS: {path} matches the MuJoCo-derived SO-101 URDF")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("write", help="write the generated URDF")
    check = subparsers.add_parser("check", help="check a URDF against generated bytes")
    check.add_argument("urdf", nargs="?", type=Path, default=URDF)
    args = parser.parse_args(argv)
    return _write() if args.command == "write" else _check(args.urdf)


if __name__ == "__main__":
    sys.exit(main())
