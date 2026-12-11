"""Record one complete lock-step run to MCAP."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, RegisterEventHandler, TimerAction
from launch.event_handlers import OnProcessExit, OnProcessStart
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ARGS = {"scene": "", "episodes": "", "results": "", "controller_model": "", "params": "", "policy": "",
        "bag": "", "step_timeout": "10.0"}


def generate_launch_description():
    declared = [DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()]
    cfg = {k: LaunchConfiguration(k) for k in ARGS}
    recorder = ExecuteProcess(cmd=["ros2", "bag", "record", "--storage", "mcap", "--max-cache-size", "0",
                                   "--output", cfg["bag"], "--topics", "/sim_state", "/joint_command"], output="screen")
    bridge = Node(package="rll_ros2", executable="sim_bridge", name="sim_bridge", output="screen", parameters=[{
        "scene": cfg["scene"], "episodes": cfg["episodes"], "results": cfg["results"],
        "step_timeout_s": ParameterValue(cfg["step_timeout"], value_type=float), "minimum_state_subscribers": 2}])
    policy = Node(package="rll_ros2", executable="policy_node", name="policy_node", output="screen", parameters=[{
        "policy": cfg["policy"], "controller_model": cfg["controller_model"], "params": cfg["params"],
        "minimum_command_subscribers": 2}])
    start_graph = RegisterEventHandler(OnProcessStart(
        target_action=recorder, on_start=[TimerAction(period=2.0, actions=[bridge, policy])]))
    stop = RegisterEventHandler(OnProcessExit(
        target_action=bridge, on_exit=[TimerAction(period=1.0, actions=[EmitEvent(event=Shutdown())])]))
    return LaunchDescription(declared + [recorder, start_graph, stop])
