"""Check the URDF verification command with a miniature source model."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import make_so101_urdf


def test_checks_urdf_generated_from_a_minimal_model(tmp_path, monkeypatch, capsys):
    source = ET.Element("mujoco")
    body = ET.SubElement(ET.SubElement(source, "worldbody"), "body", name="base")
    for name in make_so101_urdf.JOINT_NAMES:
        body = ET.SubElement(body, "body", name=f"{name}_link", pos="0 0 .1")
        ET.SubElement(body, "joint", name=name, range="-1 1")
    ET.SubElement(body, "site", name="gripperframe", pos="0 0 .02")
    mjcf, urdf = tmp_path / "arm.xml", tmp_path / "arm.urdf"
    ET.ElementTree(source).write(mjcf)
    monkeypatch.setattr(make_so101_urdf, "MJCF", mjcf)
    monkeypatch.setattr(make_so101_urdf, "URDF", urdf)
    monkeypatch.setattr(make_so101_urdf, "ROOT", tmp_path)

    assert make_so101_urdf.main(["write"]) == 0
    document = ET.parse(urdf).getroot()
    assert document.tag == "robot"
    origin = document.find("joint[@name='gripper']/origin")
    assert [float(value) for value in origin.get("xyz").split()] == [0.0, 0.0, 0.1]
    assert [float(value) for value in origin.get("rpy").split()] == [0.0, 0.0, 0.0]
    assert document.find("joint[@name='gripperframe_fixed']/parent").get("link") == "gripper_link"
    assert make_so101_urdf.main(["check", str(urdf)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "PASS: wrote arm.urdf",
        f"PASS: {urdf} matches the MuJoCo-derived SO-101 URDF",
    ]


@pytest.mark.parametrize("contents", [None, b"<robot>"], ids=["missing", "malformed"])
def test_invalid_urdf_reports_one_failure(tmp_path, capsys, contents):
    urdf = tmp_path / "bad.urdf"
    if contents is not None:
        urdf.write_bytes(contents)

    assert make_so101_urdf.main(["check", str(urdf)]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert len(captured.out.splitlines()) == 1
    assert captured.out.startswith(f"FAIL: {urdf}:")
    assert "Traceback" not in captured.out
