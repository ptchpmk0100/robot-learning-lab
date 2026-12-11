"""Replay recorded commands into a fresh simulator and compare every state."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ARGS = {"scene": "", "episodes": "", "results": "", "bag": "", "status": "", "comparison": "",
        "step_timeout": "10.0"}


def generate_launch_description():
    declared = [DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()]
    cfg = {k: LaunchConfiguration(k) for k in ARGS}
    bridge = Node(package="rll_ros2", executable="sim_bridge", name="sim_bridge", output="screen", parameters=[{
        "scene": cfg["scene"], "episodes": cfg["episodes"], "results": cfg["results"],
        "step_timeout_s": ParameterValue(cfg["step_timeout"], value_type=float)}])
    replay = Node(package="rll_ros2", executable="bag_replay_node", name="bag_replay", output="screen", parameters=[{
        "bag": cfg["bag"], "status": cfg["status"], "comparison": cfg["comparison"]}])
    stop_bridge = RegisterEventHandler(OnProcessExit(target_action=bridge, on_exit=[EmitEvent(event=Shutdown())]))
    stop_replay = RegisterEventHandler(OnProcessExit(target_action=replay, on_exit=[EmitEvent(event=Shutdown())]))
    return LaunchDescription(declared + [bridge, replay, stop_bridge, stop_replay])
