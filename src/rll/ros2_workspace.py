"""The ROS 2 workspace of I1 (`ros2/`): where it is, how to build it, how to run commands inside a sourced ROS shell.

ROS 2 Jazzy's tools run on the system Python. Our Python commands run under `env -u PYTHONPATH uv run`, so every ROS
command goes through `ros_shell`, a bash that sources Jazzy's setup file itself and sees neither the uv virtual
environment nor its `python` on PATH (colcon and ament pick up the first Python they find).
"""
from __future__ import annotations

import os
import shlex
import signal
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO / "ros2"
VENDOR = REPO / "vendor" / "teleop-il"
VENDOR_CPP = VENDOR / "cpp"
POLICY_DEFAULT = VENDOR / "models" / "state_policy_v2" / "copies_seed0"
ROS_SETUP = Path("/opt/ros/jazzy/setup.bash")
BUILD_DIR = REPO / "build"


def vendor_commit() -> str:
    return subprocess.run(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def _ros_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    venv = env.pop("VIRTUAL_ENV", None)
    if venv:
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep)
                                       if not p.startswith(venv))
    return env


def ros_shell(command: str, cwd: Path | None = None, check: bool = True, timeout: float | None = None,
              extra_setup: Path | None = None) -> subprocess.CompletedProcess:
    """Run `command` in bash after sourcing Jazzy (and the workspace's install, if `extra_setup` names its setup.bash).

    The command runs in its own process group; on `timeout` the whole group is killed (a launch file leaves nodes behind
    otherwise) and subprocess.TimeoutExpired is raised."""
    source = f"source {shlex.quote(str(ROS_SETUP))}"
    if extra_setup is not None:
        source += f" && source {shlex.quote(str(extra_setup))}"
    proc = subprocess.Popen(["bash", "-c", f"{source} && {command}"], cwd=cwd, env=_ros_env(), text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        try:
            out, err = proc.communicate(timeout=10)       # a process outside the group may still hold the pipes
        except subprocess.TimeoutExpired:
            out, err = "", "(output lost: a process outside the killed group kept the pipes open)"
        raise subprocess.TimeoutExpired(command, timeout, output=out, stderr=err) from None
    done = subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
    if check:
        done.check_returncode()
    return done


def ros_available() -> bool:
    if not ROS_SETUP.exists():
        return False
    return ros_shell("command -v ros2 && command -v colcon", check=False).returncode == 0


def build_vendor_rollout() -> Path:
    """The vendor C++ executables, built into our own gitignored `build/` (the submodule is never written to)."""
    from teleop_il.cpp_parity import build
    return build(BUILD_DIR / "vendor-cpp").parent / "policy_v2_rollout"


def build_workspace() -> Path:
    """colcon build of `ros2/` against the Python wheel's MuJoCo and the pinned ONNX Runtime; returns `ros2/install`."""
    import mujoco
    from teleop_il.cpp_parity import ORT_DIR
    cmake_args = f"-DMUJOCO_DIR={Path(mujoco.__file__).parent} -DONNXRUNTIME_DIR={ORT_DIR} -DCMAKE_BUILD_TYPE=Release"
    done = ros_shell(f"colcon build --cmake-args {cmake_args}", cwd=WORKSPACE, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"colcon build failed (exit {done.returncode}):\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    return WORKSPACE / "install"
