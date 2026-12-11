#!/usr/bin/env python3
"""Test helper: make one semantic corruption in a rosbag2 MCAP."""
import argparse

import rosbag2_py
from rclpy.serialization import deserialize_message, serialize_message
from rll_interfaces.msg import JointCommand


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("mode", choices=("edit-command", "drop-message"))
    args = parser.parse_args()
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=args.source, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    topics = reader.get_all_topics_and_types()
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=args.destination, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    for topic in topics:
        writer.create_topic(topic)
    changed = False
    while reader.has_next():
        topic, data, timestamp = reader.read_next()
        if not changed and topic == "/joint_command":
            changed = True
            if args.mode == "drop-message":
                continue
            message = deserialize_message(data, JointCommand)
            message.ctrl[0] += 0.125
            data = serialize_message(message)
        writer.write(topic, data, timestamp)
    reader.close()
    writer.close()
    if not changed:
        raise SystemExit("no joint_command in source bag")


if __name__ == "__main__":
    main()
