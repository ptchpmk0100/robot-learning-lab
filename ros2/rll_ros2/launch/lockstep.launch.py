"""One command for the whole graph: `ros2 launch rll_ros2 lockstep.launch.py scene:=... episodes:=... results:=...
controller_model:=... params:=... policy:=(MODEL.onnx|hold|random:SEED)`. The simulator bridge ends when the last episode is
done (or on any lock-step error); that shuts the policy node down with it."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ARGS = {"scene": "", "episodes": "", "results": "", "controller_model": "", "params": "", "policy": "",
        "fault": "none", "step_timeout": "10.0"}


def generate_launch_description():
    declared = [DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()]
    cfg = {k: LaunchConfiguration(k) for k in ARGS}
    bridge = Node(package="rll_ros2", executable="sim_bridge", name="sim_bridge", output="screen", parameters=[{
        "scene": cfg["scene"], "episodes": cfg["episodes"], "results": cfg["results"],
        "step_timeout_s": ParameterValue(cfg["step_timeout"], value_type=float)}])
    policy = Node(package="rll_ros2", executable="policy_node", name="policy_node", output="screen", parameters=[{
        "policy": cfg["policy"], "controller_model": cfg["controller_model"], "params": cfg["params"],
        "fault": cfg["fault"]}])
    stop = RegisterEventHandler(OnProcessExit(target_action=bridge, on_exit=[EmitEvent(event=Shutdown())]))
    return LaunchDescription(declared + [bridge, policy, stop])
