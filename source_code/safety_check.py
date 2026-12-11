#!/usr/bin/env python3

import sys

import rclpy
from rclpy.node import Node

from moveit_msgs.srv import GetPlanningScene
from moveit_msgs.msg import PlanningSceneComponents

from safety_limits import (
    SAFE_JOINT_LIMITS_DEG,
    JOINT_LIMIT_BUFFER_DEG,
    validate_safety_configuration,
)


REQUIRED_OBJECTS = {
    "bin_floor",
    "bin_wall_1",
    "bin_wall_2",
    "bin_wall_3",
    "bin_wall_4",
    "bin_corner_1",
    "bin_corner_2",
    "bin_corner_3",
    "bin_corner_4",
    "room_floor_left",
    "room_floor_right",
    "room_floor_bottom",
    "room_floor_top",
    "ceiling",
    "pole",
    "physical_partial_wall",
    "safety_wall_C1_C2",
    "safety_wall_C2_C3",
    "safety_wall_C1_C4_far",
}


class SafetyCheck(Node):
    def __init__(self):
        super().__init__("safety_check")

        self.client = self.create_client(
            GetPlanningScene,
            "/get_planning_scene",
        )

    def check(self):
        try:
            validate_safety_configuration()
        except Exception as exc:
            print("\n==========================================")
            print("SAFETY CHECK FAILED")
            print("PHYSICAL MOTION BLOCKED")
            print("==========================================")
            print(f"Invalid numerical safety configuration: {exc}")
            print("==========================================")
            return False

        if not self.client.wait_for_service(timeout_sec=5.0):
            print("\nSAFETY CHECK FAILED")
            print("/get_planning_scene is not available.")
            return False

        req = GetPlanningScene.Request()
        req.components.components = (
            PlanningSceneComponents.WORLD_OBJECT_NAMES
            | PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        )

        future = self.client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        result = future.result()

        if result is None:
            print("\nSAFETY CHECK FAILED")
            print("Could not read MoveIt planning scene.")
            return False

        found = {
            obj.id
            for obj in result.scene.world.collision_objects
        }

        missing = REQUIRED_OBJECTS - found

        if missing:
            print("\n==========================================")
            print("SAFETY CHECK FAILED")
            print("PHYSICAL MOTION BLOCKED")
            print("==========================================")
            print("Missing collision objects:")

            for name in sorted(missing):
                print(" -", name)

            print("==========================================")
            return False

        print("\n==========================================")
        print("SAFETY CHECK PASSED")
        print(f"{len(REQUIRED_OBJECTS)} required collision objects present.")
        print(
            f"Joint safety buffer: {JOINT_LIMIT_BUFFER_DEG:.1f} deg "
            "on all six axes."
        )
        print(
            "Joint angle wraps: normalized to the closest safe "
            "equivalent representation before preview/execution."
        )
        print("Buffered joint ranges:")

        for axis, (lo, hi) in enumerate(SAFE_JOINT_LIMITS_DEG, start=1):
            print(f"  A{axis}: [{lo:.1f}, {hi:.1f}] deg")

        print("Physical motion may proceed only through validated paths.")
        print("==========================================")
        return True


def check_safety():
    rclpy.init()
    node = SafetyCheck()

    try:
        return node.check()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(0 if check_safety() else 1)
