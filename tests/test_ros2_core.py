"""I1 T1: the ROS 2 package's policy core is the vendor controller and policy, not a rewrite, and built in our workspace it
gives the same numbers as the vendor executable (ONNX within 1e-6, controller within 1e-9; contract: a check must fail
loudly, so a missing ROS install is a skip with a message only where ROS is genuinely absent)."""
import numpy as np
import pytest

from rll import ros2_workspace as ws

ONNX_TOLERANCE = 1e-6
CONTROLLER_TOLERANCE = 1e-9


def _vendor_region() -> str:
    lines = (ws.VENDOR_CPP / "policy_v2_rollout.cc").read_text().splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.startswith("#include <onnxruntime_cxx_api.h>"))
    stop = next(i for i, l in enumerate(lines) if l.startswith("int rollout("))
    return "".join(lines[start:stop])


def test_policy_core_header_holds_the_vendor_code_verbatim():
    header = (ws.WORKSPACE / "rll_ros2" / "include" / "rll_ros2" / "policy_core.hpp").read_text()
    assert _vendor_region() in header, (
        "policy_core.hpp no longer contains the vendor controller and policy verbatim; if the submodule pointer moved, "
        "regenerate the header with ros2/tools/make_policy_core.sh and rerun core_check")


def test_the_pinned_vendor_commit_is_recorded_in_the_header():
    header = (ws.WORKSPACE / "rll_ros2" / "include" / "rll_ros2" / "policy_core.hpp").read_text()
    assert ws.vendor_commit() in header


@pytest.mark.slow
def test_core_check_matches_the_vendor_executable(tmp_path):
    if not ws.ros_available():
        pytest.skip("ROS 2 Jazzy (ros2, colcon) is not installed on this machine: the ROS checks cannot run")
    from teleop_il.cpp_policy_v2_parity import cpp_controller, cpp_infer_v2

    vendor = ws.build_vendor_rollout()
    core = ws.build_workspace() / "rll_ros2" / "lib" / "rll_ros2" / "core_check"
    assert core.exists(), f"{core} was not built"
    policy = ws.POLICY_DEFAULT / "policy.onnx"

    rng = np.random.default_rng(0)
    obs = rng.normal(0.0, 0.05, size=(40, 6))
    a = cpp_infer_v2(vendor, policy, obs, tmp_path / "vendor_infer")
    b = cpp_infer_v2(core, policy, obs, tmp_path / "core_infer")
    assert a.shape == b.shape
    assert np.abs(a - b).max() <= ONNX_TOLERANCE

    from teleop_il.env import HOME_ARM
    joints = np.array(HOME_ARM)[None, :].repeat(30, axis=0) + rng.normal(0, 0.05, (30, len(HOME_ARM)))
    joints = np.column_stack([joints, np.zeros(30)])
    targets = np.column_stack([rng.uniform(0.15, 0.30, 30), rng.uniform(-0.1, 0.1, 30), rng.uniform(0.02, 0.15, 30)])
    closed = rng.integers(0, 2, 30)
    va, vp = cpp_controller(vendor, joints, targets, closed, tmp_path / "vendor_ctl")
    ca, cp = cpp_controller(core, joints, targets, closed, tmp_path / "core_ctl")
    assert max(np.abs(va - ca).max(), np.abs(vp - cp).max()) <= CONTROLLER_TOLERANCE


def test_a_ros_install_is_never_skipped_silently():
    """Guard against a vacuous skip: if the Jazzy setup file exists, ros_available must say so."""
    if ws.ROS_SETUP.exists():
        assert ws.ros_available(), f"{ws.ROS_SETUP} exists but ros2/colcon were not found after sourcing it"


def test_the_policy_node_reads_the_actuator_ranges_from_the_controller_model_and_they_equal_the_scenes():
    """The random policy draws within the actuator ranges; the vendor rollout reads them from the scene, the policy node
    only has the controller model. They must be the same numbers, or the random null check would silently diverge."""
    from teleop_il.env import build_model
    assert np.array_equal(build_model(with_cube=True).actuator_ctrlrange, build_model(with_cube=False).actuator_ctrlrange)
