#!/usr/bin/env python3
"""Plan saved VLM geometry through the existing RViz-only safety pipeline."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from click_to_move import (
    HOME_JOINTS_DEG,
    JOINT_NAMES,
    plan_surface_target,
    preview_and_maybe_execute,
    send_to_fake_controller,
    sync_rviz_to_real_state,
    _rviz_seconds_per_point,
)
from kuka_client import KukaConfig
from robot_motion import MoveItBridge
from safety_limits import SAFE_JOINT_LIMITS_DEG
from surface_target import SurfaceTarget
from axial_contact import load_contact_spec


CONTACT_CONFIG = Path(os.environ.get("KUKA_VLM_CONTACT_CONFIG", "/home/lab/vlm_contact_config.json"))


class StaticHomeState:
    """Simulation-only HOME state; never opens OpenShowVar or EthernetKRL."""

    def get_joints(self):
        return list(HOME_JOINTS_DEG)


def publish_visible_trajectory(moveit, current_rad, waypoints_rad):
    """Publish the frozen path to RViz's Trajectory display, not only fake hardware."""
    publisher = moveit.create_publisher(
        DisplayTrajectory, "/display_planned_path", 10
    )
    message = DisplayTrajectory()
    message.model_id = "kuka_kr6_r900_2"
    message.trajectory_start.joint_state = JointState()
    message.trajectory_start.joint_state.name = list(JOINT_NAMES)
    message.trajectory_start.joint_state.position = list(current_rad)
    robot_trajectory = RobotTrajectory()
    robot_trajectory.joint_trajectory.joint_names = list(JOINT_NAMES)
    for index, joints in enumerate(waypoints_rad, start=1):
        point = JointTrajectoryPoint()
        point.positions = list(joints)
        elapsed = 0.35 * index
        point.time_from_start = Duration(
            sec=int(elapsed),
            nanosec=int((elapsed - int(elapsed)) * 1_000_000_000),
        )
        robot_trajectory.joint_trajectory.points.append(point)
    message.trajectory.append(robot_trajectory)
    # Give RViz time to discover the short-lived publisher, then publish twice.
    for _ in range(2):
        publisher.publish(message)
        rclpy.spin_once(moveit, timeout_sec=0.35)


def surface_from_candidate(candidate):
    return SurfaceTarget(
        pixel_u=int(candidate["pixel_uv"][0]),
        pixel_v=int(candidate["pixel_uv"][1]),
        clicked_depth_m=float(candidate["clicked_depth_m"]),
        surface_point_base=np.asarray(candidate["surface_point_base"], dtype=float),
        normal_base=np.asarray(candidate["normal_base"], dtype=float),
        approach_point_base=np.asarray(candidate["approach_point_base"], dtype=float),
        plane_rms_m=float(candidate["plane_rms_m"]),
        inlier_count=int(candidate["inlier_count"]),
        raw_count=int(candidate["raw_count"]),
        inlier_ratio=float(candidate["inlier_ratio"]),
        planarity_ratio=float(candidate["planarity_ratio"]),
        temporal_valid_frames=int(candidate["temporal_valid_frames"]),
        temporal_total_frames=int(candidate["temporal_total_frames"]),
        temporal_normal_inlier_frames=int(candidate["temporal_normal_inlier_frames"]),
        normal_median_deviation_deg=float(candidate["normal_median_deviation_deg"]),
        normal_p90_deviation_deg=float(candidate["normal_p90_deviation_deg"]),
    )


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--geometry", type=Path)
    group.add_argument("--frozen-plan", type=Path)
    parser.add_argument("--plan-output", type=Path)
    args = parser.parse_args()

    if args.frozen_plan:
        frozen = json.loads(args.frozen_plan.read_text(encoding="utf-8"))
        if frozen.get("schema") not in {
            "kuka_vlm_frozen_plan_v1", "kuka_vlm_frozen_plan_v2"
        }:
            raise ValueError("Unsupported frozen-plan schema")
        rclpy.init()
        moveit = MoveItBridge()
        try:
            moveit.wait_for_services()
            current_rad = [np.deg2rad(value) for value in frozen["current_deg"]]
            waypoints_rad = [
                [np.deg2rad(value) for value in point]
                for point in frozen["waypoints_deg"]
            ]
            sync_rviz_to_real_state(moveit, current_rad)
            publish_visible_trajectory(moveit, current_rad, waypoints_rad)
            send_to_fake_controller(
                moveit,
                waypoints_rad,
                seconds_per_point=_rviz_seconds_per_point(len(waypoints_rad)),
            )
            print("VLM RVIZ REPLAY SUCCESS")
            return 0
        finally:
            moveit.destroy_node()
            rclpy.shutdown()

    geometry = json.loads(args.geometry.read_text(encoding="utf-8"))

    real_state = StaticHomeState()
    config = KukaConfig(joint_limits_deg=SAFE_JOINT_LIMITS_DEG)
    rclpy.init()
    moveit = MoveItBridge()
    failures = []
    try:
        moveit.wait_for_services()
        for candidate in geometry["candidates"]:
            try:
                plan = plan_surface_target(
                    real_state=real_state,
                    moveit=moveit,
                    config=config,
                    surface=surface_from_candidate(candidate),
                    source=f"vlm:{candidate['object_id']}:rank{candidate['rank']}",
                    contact_spec=load_contact_spec(CONTACT_CONFIG),
                )
                if args.plan_output:
                    payload = {
                        "schema": "kuka_vlm_frozen_plan_v2",
                        "motion_mode": "axial_contact",
                        "source": plan.source,
                        "geometry_path": str(args.geometry.resolve()),
                        "geometry_sha256": hashlib.sha256(
                            args.geometry.read_bytes()
                        ).hexdigest(),
                        "candidate_rank": int(candidate["rank"]),
                        "object_id": str(candidate["object_id"]),
                        "current_deg": [float(value) for value in plan.current_deg],
                        "waypoints_deg": [
                            [float(value) for value in point]
                            for point in plan.waypoints_deg
                        ],
                        "phases_deg": plan.phases_deg,
                        "contact_validation": plan.contact_validation,
                        "route_validation": plan.route_validation,
                    }
                    args.plan_output.parent.mkdir(parents=True, exist_ok=True)
                    temporary = args.plan_output.with_suffix(".tmp")
                    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                    temporary.replace(args.plan_output)
                publish_visible_trajectory(
                    moveit, plan.current_rad, plan.waypoints_rad
                )
                preview_and_maybe_execute(
                    plan=plan,
                    real_state=real_state,
                    motion_kuka=None,
                    moveit=moveit,
                    execute_enabled=False,
                )
                print(
                    "VLM RVIZ SUCCESS: "
                    f"object={candidate['object_id']} rank={candidate['rank']}"
                )
                return 0
            except Exception as exc:
                failures.append({"rank": candidate["rank"], "error": str(exc)})
                print(f"Candidate rank {candidate['rank']} rejected: {exc}")
        raise RuntimeError(f"All VLM geometry candidates were rejected: {failures}")
    finally:
        moveit.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
