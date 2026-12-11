#!/usr/bin/env python3

import re
import math
import rclpy
from rclpy.node import Node

from py_openshowvar import openshowvar
from moveit_msgs.srv import GetPositionFK


KUKA_IP = "192.0.2.1"
KUKA_PORT = 7000


def read_axis_act(robot):
    raw = robot.read("$AXIS_ACT")

    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")

    print("\nRaw $AXIS_ACT:")
    print(raw)

    joints_deg = []

    for i in range(1, 7):
        m = re.search(
            rf"A{i}\s*[:=]?\s*([-+]?\d+(?:\.\d+)?)",
            raw,
            re.IGNORECASE
        )

        if not m:
            raise RuntimeError(f"Could not find A{i} in $AXIS_ACT")

        joints_deg.append(float(m.group(1)))

    return joints_deg


class TCPMeter(Node):
    def __init__(self):
        super().__init__("tcp_meter")

        self.fk_client = self.create_client(
            GetPositionFK,
            "/compute_fk"
        )

        print("Waiting for /compute_fk...")
        self.fk_client.wait_for_service()

    def compute_tcp(self, joints_deg):
        req = GetPositionFK.Request()

        req.header.frame_id = "base_link"
        req.fk_link_names = ["vacuum_tcp"]

        req.robot_state.joint_state.name = [
            "joint_1",
            "joint_2",
            "joint_3",
            "joint_4",
            "joint_5",
            "joint_6",
        ]

        req.robot_state.joint_state.position = [
            math.radians(v) for v in joints_deg
        ]

        future = self.fk_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        result = future.result()

        if result is None:
            raise RuntimeError("FK service returned no result")

        if len(result.pose_stamped) == 0:
            raise RuntimeError("FK returned no pose")

        pose = result.pose_stamped[0].pose

        return pose.position.x, pose.position.y, pose.position.z


def main():
    rclpy.init()

    node = TCPMeter()

    print(f"KUKA: {KUKA_IP}:{KUKA_PORT}")

    print("\n==========================================")
    print("TCP MEASUREMENT TOOL")
    print("Manually jog the REAL robot.")
    print("Press ENTER to read vacuum_tcp position.")
    print("Type q + ENTER to quit.")
    print("==========================================")

    try:
        while True:
            cmd = input("\nENTER = measure, q = quit: ").strip().lower()

            if cmd == "q":
                break

            print(f"Connecting to KUKA at {KUKA_IP}:{KUKA_PORT}...")
            robot = openshowvar(KUKA_IP, KUKA_PORT)
            joints_deg = read_axis_act(robot)

            x, y, z = node.compute_tcp(joints_deg)

            print("\n------------------------------------------")
            print("REAL KUKA JOINTS [deg]")
            print(
                "  ".join(
                    f"A{i+1}={joints_deg[i]:.3f}"
                    for i in range(6)
                )
            )

            print("\nvacuum_tcp in base_link [m]")
            print(f"X = {x:.6f}")
            print(f"Y = {y:.6f}")
            print(f"Z = {z:.6f}")
            print("------------------------------------------")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
