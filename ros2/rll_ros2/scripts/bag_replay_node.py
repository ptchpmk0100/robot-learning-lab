#!/usr/bin/env python3
"""Replay JointCommand messages only when the matching fresh SimState arrives."""
import math
from pathlib import Path

import rclpy
import rosbag2_py
from rclpy.node import Node
from rclpy.serialization import deserialize_message
from rll_interfaces.msg import JointCommand, SimState


class ReplayError(ValueError):
    pass


def load_transcript(uri):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=uri, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    types = {x.name: x.type for x in reader.get_all_topics_and_types()}
    expected = {"/sim_state": "rll_interfaces/msg/SimState", "/joint_command": "rll_interfaces/msg/JointCommand"}
    if {name: types.get(name) for name in expected} != expected:
        raise ReplayError(f"bag topics/types differ: {types}")
    states, commands = [], []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/sim_state":
            states.append(deserialize_message(data, SimState))
        elif topic == "/joint_command":
            commands.append(deserialize_message(data, JointCommand))
    reader.close()
    if not states:
        raise ReplayError("bag has no sim_state messages")
    if len(states) != len(commands) + 1:
        raise ReplayError(f"bag has {len(states)} states and {len(commands)} commands; expected one terminal state")
    for i, (state, command) in enumerate(zip(states[:-1], commands, strict=True)):
        if state.done:
            raise ReplayError(f"state message {i} is terminal before the end")
        if (state.episode, state.step) != (command.episode, command.step):
            raise ReplayError(f"message {i} ids differ: state ({state.episode}, {state.step}), command "
                              f"({command.episode}, {command.step})")
        if state.reset != (state.step == 0):
            raise ReplayError(f"state message {i} has reset={state.reset} at step {state.step}")
        if i and (state.episode, state.step) <= (states[i - 1].episode, states[i - 1].step):
            raise ReplayError(f"state message {i} is out of order or duplicated")
        if not all(math.isfinite(x) for x in (*state.qpos, *command.ctrl)):
            raise ReplayError(f"message {i} contains a non-finite number")
    terminal = states[-1]
    if not terminal.done or terminal.episode != states[-2].episode + 1:
        raise ReplayError("last state is not the terminal state after the final episode")
    return states, commands


class BagReplay(Node):
    def __init__(self):
        super().__init__("bag_replay")
        bag = self.declare_parameter("bag", "").value
        status = self.declare_parameter("status", "").value
        comparison = self.declare_parameter("comparison", "").value
        if not bag or not status or not comparison:
            raise ReplayError("parameters bag, status and comparison are required")
        self.status = Path(status)
        self.comparison = Path(comparison)
        try:
            self.states, self.commands = load_transcript(bag)
        except Exception as ex:
            self.status.write_text(f"error: {ex}\n")
            raise
        self.index = 0
        self.lines = []
        qos = rclpy.qos.QoSProfile(history=rclpy.qos.HistoryPolicy.KEEP_ALL,
                                   reliability=rclpy.qos.ReliabilityPolicy.RELIABLE)
        self.publisher = self.create_publisher(JointCommand, "joint_command", qos)
        self.subscription = self.create_subscription(SimState, "sim_state", self.on_state, qos)

    def fail(self, text):
        self.status.write_text(f"error: {text}\n")
        self.get_logger().error(text)
        rclpy.shutdown()

    def on_state(self, live):
        if self.index >= len(self.states):
            self.fail("fresh simulator published more states than the bag")
            return
        recorded = self.states[self.index]
        scalar_fields = ("episode", "step", "reset", "done")
        for field in scalar_fields:
            if getattr(live, field) != getattr(recorded, field):
                self.fail(f"first differing state {self.index}, field {field}: bag {getattr(recorded, field)!r}, "
                          f"fresh {getattr(live, field)!r}")
                return
        for field, (wanted, got) in enumerate(zip(recorded.qpos, live.qpos, strict=True)):
            if wanted != got:
                self.fail(f"first differing state {self.index}, field qpos[{field}]: bag {wanted:.17g}, fresh {got:.17g}")
                return
        self.lines.append(f"{live.episode} {live.step} {int(live.reset)} {int(live.done)}\n")
        if live.done:
            if self.index != len(self.commands):
                self.fail(f"fresh simulator ended after {self.index} commands, bag has {len(self.commands)}")
                return
            self.comparison.write_text("".join(self.lines))
            self.status.write_text(f"ok: {len(self.commands)} commands, {len(self.states)} states equal\n")
            rclpy.shutdown()
            return
        self.publisher.publish(self.commands[self.index])
        self.index += 1


def main():
    rclpy.init()
    node = None
    status = None
    try:
        node = BagReplay()
        status = node.status
        rclpy.spin(node)
    except Exception as ex:
        if node is not None:
            status = node.status
        if status:
            status.write_text(f"error: {ex}\n")
        print(f"bag_replay: {ex}")
        raise SystemExit(1) from None
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
