#!/usr/bin/env python3

import argparse
from dataclasses import dataclass, field
import hashlib
import math
import re
import select
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
import rclpy
from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus
from moveit_msgs.msg import MoveItErrorCodes

from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from kuka_client import (
    KukaClient,
    KukaConfig,
    KukaStateReader as RealKukaState,
    format_joints,
)
from robot_motion import (
    MoveItBridge,
    JOINT_NAMES,
    deg_to_rad,
    rad_to_deg,
    validate_planned_waypoints,
    remove_collinear_waypoints,
    densify_and_validate_collision_free,
    execute_waypoints,
)
from safety_limits import (
    PICK_A6_MAX_DELTA_DEG,
    PICK_POLE_CLEARANCE_M,
    SAFE_JOINT_LIMITS_DEG,
    is_target_safe,
    pick_a6_bounds_deg,
    validate_joint_safety,
    validate_pick_a1,
    validate_pick_a6,
)
from surface_target import (
    APPROACH_DISTANCE_M,
    TEMPORAL_FRAME_COUNT,
    SurfaceTarget,
    estimate_surface_target,
)
from axial_contact import build_validated_axial_contact_segment


# ============================================================
# CONFIG
# ============================================================

CAMERA_SERIAL = "000000000000"
# The modeled suction direction is taken as +Z of vacuum_tcp.
# To approach a surface, +Z points INTO the surface, therefore
# tool +Z is aligned with -surface_normal.
TOOL_APPROACH_AXIS_LOCAL = np.array([0.0, 0.0, 1.0], dtype=float)

# Roll around the suction axis has no functional effect on a round
# suction cup. Candidate 0 preserves the current roll as closely as
# possible; alternatives are deterministic fallbacks, not a brute-force
# orientation search.
ROLL_CANDIDATE_OFFSETS_DEG = (0.0,)
CURRENT_ORIENTATION_KEEP_TOL_DEG = 2.0

PHYSICAL_START_STATE_TOLERANCE_DEG = 0.5
RVIZ_SECONDS_PER_POINT = 0.005
RVIZ_MIN_PREVIEW_DURATION_S = 8.0
MAX_PATH_ATTEMPTS = 8
MAX_TARGET_PLANNING_BUDGET_S = 60.0
PICK_PLANNING_REQUEST_S = 4.0
PLANNER_TIMEOUT_EXTENSION_S = 20.0
MAX_TIMEOUT_EXTRA_ATTEMPTS = 2
MAX_OPTIONAL_ROUTE_ATTEMPTS = 1
OPTIONAL_ROUTE_SEARCH_BUDGET_S = 10.0
A1_DEPARTURE_DEG = 1.0
A1_PREFERRED_START_DEG = 4.0
MAX_RECOVERY_PLAN_ATTEMPTS = 6
MAX_RECOVERY_SHORTCUT_CHECKS = 12
DEPTH_COLLECTION_TIMEOUT_S = 10.0
MAX_INCOMPLETE_FRAMESETS = 10

# Safe camera-clear / drop-off pose measured on the physical KUKA.
HOME_JOINTS_DEG = [
    93.176,
    -117.788,
    133.627,
    177.192,
    -49.853,
    -124.204,
]


# ============================================================
# TARGET INPUT ABSTRACTION
# ============================================================

@dataclass(frozen=True)
class PixelTarget:
    u: int
    v: int
    source: str = "mouse"


class RealSenseCaptureError(RuntimeError):
    """Camera capture/alignment failed after bounded recovery."""


class RealSenseCamera:
    """Own one D415 stream and recover a transient align block failure once."""

    def __init__(self, serial, width=640, height=480, fps=30):
        self.serial = str(serial)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        try:
            rs.log_to_console(rs.log_severity.warn)
        except Exception:
            pass
        self.config = rs.config()
        self.config.enable_device(self.serial)
        self.config.enable_stream(
            rs.stream.depth, self.width, self.height, rs.format.z16, self.fps
        )
        self.config.enable_stream(
            rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps
        )

        self.pipeline = None
        self.profile = None
        self.align = None
        self.intrinsics = None
        self.consecutive_align_errors = 0
        self.consecutive_incomplete_framesets = 0
        self.pipeline_restart_used = False
        self._start_pipeline()

    def _start_pipeline(self):
        self.pipeline = rs.pipeline()
        try:
            self.profile = self.pipeline.start(self.config)
        except Exception as exc:
            raise RealSenseCaptureError(
                f"RealSense pipeline start failed for serial {self.serial}: {exc}"
            ) from exc

        self.align = rs.align(rs.stream.color)
        color_profile = (
            self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        )
        self.intrinsics = color_profile.get_intrinsics()

        try:
            device = self.profile.get_device()
            name = device.get_info(rs.camera_info.name)
            firmware = device.get_info(rs.camera_info.firmware_version)
            print(
                f"RealSense active: {name}, serial={self.serial}, "
                f"firmware={firmware}, color={self.width}x{self.height}"
                f"@{self.fps}fps"
            )
        except Exception as exc:
            print(f"RealSense profile metadata unavailable: {exc}")

    @staticmethod
    def _frame_description(frame):
        if not frame:
            return "missing"
        try:
            profile = frame.get_profile()
            return (
                f"frame={frame.get_frame_number()} "
                f"timestamp_ms={frame.get_timestamp():.3f} "
                f"stream={profile.stream_type()} format={profile.format()}"
            )
        except Exception:
            return "present (metadata unavailable)"

    def next_aligned_frames(self, timeout_ms=1000):
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=int(timeout_ms))
        except Exception as exc:
            raise RealSenseCaptureError(
                f"RealSense wait_for_frames failed: {exc}"
            ) from exc

        raw_depth = frames.get_depth_frame()
        raw_color = frames.get_color_frame()
        if not raw_depth or not raw_color:
            self.consecutive_incomplete_framesets += 1
            print(
                "Dropping incomplete RealSense frameset "
                f"({self.consecutive_incomplete_framesets}/"
                f"{MAX_INCOMPLETE_FRAMESETS}): depth="
                f"{self._frame_description(raw_depth)}; color="
                f"{self._frame_description(raw_color)}"
            )
            if self.consecutive_incomplete_framesets > MAX_INCOMPLETE_FRAMESETS:
                raise RealSenseCaptureError(
                    "Too many consecutive framesets lacked depth or color data."
                )
            return None

        self.consecutive_incomplete_framesets = 0
        try:
            aligned = self.align.process(frames)
        except Exception as exc:
            self.consecutive_align_errors += 1
            print(
                "RealSense align.process failed "
                f"({self.consecutive_align_errors} consecutive): depth="
                f"{self._frame_description(raw_depth)}; color="
                f"{self._frame_description(raw_color)}; error={exc}"
            )

            if self.consecutive_align_errors == 1:
                self.align = rs.align(rs.stream.color)
                print("Recreated RealSense align block; dropping failed frameset.")
                return None

            if (
                self.consecutive_align_errors == 2
                and not self.pipeline_restart_used
            ):
                try:
                    self.pipeline.stop()
                except Exception as stop_exc:
                    print(f"RealSense stop before recovery restart: {stop_exc}")
                self.pipeline_restart_used = True
                self._start_pipeline()
                print(
                    "Restarted the same RealSense stream once after consecutive "
                    "alignment failures; refreshed color intrinsics."
                )
                return None

            raise RealSenseCaptureError(
                "RealSense alignment still fails after recreating align and "
                f"one pipeline restart: {exc}"
            ) from exc

        self.consecutive_align_errors = 0
        return aligned

    def close(self):
        if self.pipeline is not None:
            self.pipeline.stop()


@dataclass
class PlannedMotion:
    source: str
    surface: SurfaceTarget
    current_deg: list
    current_rad: list
    target_pose: PoseStamped
    waypoints_deg: list
    waypoints_rad: list
    orientation_label: str
    score: float
    phases_deg: dict = field(default_factory=dict)
    contact_validation: dict = field(default_factory=dict)
    route_validation: dict = field(default_factory=dict)


pending_target = None
ui_status = "Ready - click a point in the camera image"


def submit_pixel_target(u, v, source="mouse"):
    """
    Single entry point for target selection.

    Today the mouse calls this. A future VLM/detector can call the same
    function with its selected pixel/region center and the rest of the
    safety/planning/execution pipeline remains unchanged.
    """
    global pending_target
    pending_target = PixelTarget(int(u), int(v), str(source))


def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        submit_pixel_target(x, y, source="mouse")


def shorten_validated_recovery_route(moveit, start_deg, waypoints_deg):
    """Try the largest joint-travel reductions without increasing command steps."""
    route = [list(start_deg), *[list(point) for point in waypoints_deg]]
    max_step = float(np.abs(np.diff(route, axis=0)).max())
    rejected = set()
    for _ in range(MAX_RECOVERY_SHORTCUT_CHECKS):
        cumulative = np.r_[0.0, np.cumsum(np.abs(np.diff(route, axis=0)).sum(axis=1))]
        shortcuts = []
        for start_index, start in enumerate(route[:-2]):
            for end_index in range(start_index + 2, len(route)):
                end = route[end_index]
                key = (tuple(start), tuple(end))
                deltas = np.abs(np.asarray(end) - start)
                savings = cumulative[end_index] - cumulative[start_index] - deltas.sum()
                if key not in rejected and savings > 1.0 and deltas.max() <= max_step:
                    shortcuts.append((savings, start_index, end_index, key))
        if not shortcuts:
            break
        _, start_index, end_index, key = max(shortcuts)
        try:
            densify_and_validate_collision_free(
                moveit, route[start_index], [route[end_index]], max_joint_step_deg=0.5,
            )
        except (RuntimeError, ValueError, TimeoutError):
            rejected.add(key)
        else:
            del route[start_index + 1:end_index]
    return route[1:]


def plan_recovery_to_home(real_state, moveit, config):
    """Plan a safety-checked recovery from the measured state to HOME.

    Recovery intentionally bypasses only the normal-operation requirement
    that the robot must already be at HOME. All joint, MoveIt, and dense
    collision validation remains active, and execution still goes through
    the normal RViz preview plus explicit approval flow.
    """
    current_deg = real_state.get_joints()
    validate_joint_safety(current_deg, "Measured recovery start state")
    current_rad = deg_to_rad(current_deg)
    home_rad = deg_to_rad(HOME_JOINTS_DEG)

    print()
    print("========================================")
    print("RECOVERY: PLAN MEASURED STATE -> HOME")
    print("Current joints: " + format_joints(current_deg))
    print("HOME joints:    " + format_joints(HOME_JOINTS_DEG))
    print("========================================")

    def validate_route(points):
        if not np.allclose(points[-1], HOME_JOINTS_DEG, rtol=0.0, atol=1e-6):
            raise RuntimeError("Recovery route ended on a different joint wrap than HOME.")
        points[-1] = list(HOME_JOINTS_DEG)
        steps = np.abs(np.diff([current_deg, *points], axis=0))
        if config.max_single_command_delta_deg > 0 and np.max(steps) > config.max_single_command_delta_deg:
            raise RuntimeError("Recovery route exceeds the driver command step limit.")
        densify_and_validate_collision_free(moveit, current_deg, points, max_joint_step_deg=0.5)
        return float(steps.sum())

    # Use the exact encoder values and subdivide long direct moves so the
    # nearest-wrap normalization cannot silently change the HOME endpoint.
    direct_step = 45.0
    if config.max_single_command_delta_deg > 0:
        direct_step = min(direct_step, config.max_single_command_delta_deg)
    direct_delta = np.asarray(HOME_JOINTS_DEG) - current_deg
    direct_count = max(1, math.ceil(float(np.max(np.abs(direct_delta))) / direct_step))
    direct = [
        (current_deg + direct_delta * (index / direct_count)).tolist()
        for index in range(1, direct_count + 1)
    ]
    try:
        travel_deg = validate_route(direct)
        waypoints_deg = direct
    except (RuntimeError, ValueError) as exc:
        print(f"Direct HOME route rejected: {exc}")
        waypoints_deg = None
        travel_deg = math.inf
        successful_routes = 0
        last_error = exc

        for attempt in range(1, MAX_RECOVERY_PLAN_ATTEMPTS + 1):
            try:
                _, raw_waypoints_rad = moveit.plan(current_rad, home_rad)
                if not raw_waypoints_rad:
                    raise RuntimeError("MoveIt returned an empty HOME recovery trajectory.")
                points = remove_collinear_waypoints(
                    current_deg,
                    validate_planned_waypoints(
                        current_deg, [*raw_waypoints_rad, home_rad],
                        config.max_single_command_delta_deg,
                    ),
                )
                candidate_travel = validate_route(points)
                print(f"Recovery route {attempt} passed: {candidate_travel:.1f}° total joint travel.")
            except (RuntimeError, ValueError, TimeoutError) as path_error:
                last_error = path_error
                print(f"Recovery route {attempt} rejected: {path_error}")
                continue
            if candidate_travel < travel_deg:
                waypoints_deg = points
                travel_deg = candidate_travel
            successful_routes += 1
            if successful_routes == 2:
                break
        if waypoints_deg is None:
            raise RuntimeError(f"No validated HOME recovery route: {last_error}") from last_error
        waypoints_deg = shorten_validated_recovery_route(moveit, current_deg, waypoints_deg)
        travel_deg = float(np.abs(np.diff([current_deg, *waypoints_deg], axis=0)).sum())

    waypoints_rad = [deg_to_rad(point) for point in waypoints_deg]

    print(
        "Recovery validation passed: "
        f"{len(waypoints_deg)} execution waypoints; "
        f"{travel_deg:.1f}° total joint travel; joint limits and dense collision checking PASS."
    )

    return PlannedMotion(
        source="recovery",
        surface=None,
        current_deg=current_deg,
        current_rad=current_rad,
        target_pose=None,
        waypoints_deg=waypoints_deg,
        waypoints_rad=waypoints_rad,
        orientation_label="HOME recovery",
        score=travel_deg,
    )


# ============================================================
# ROTATION / ORIENTATION HELPERS
# ============================================================

def _normalize(vector, name):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))

    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"{name} is degenerate.")

    return vector / norm


def quaternion_to_matrix(q):
    x = float(q.x)
    y = float(q.y)
    z = float(q.z)
    w = float(q.w)

    norm = math.sqrt(x * x + y * y + z * z + w * w)

    if norm < 1e-12:
        raise ValueError("Current TCP quaternion is invalid.")

    x /= norm
    y /= norm
    z /= norm
    w /= norm

    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=float,
    )


def matrix_to_quaternion(rotation):
    r = np.asarray(rotation, dtype=float)
    trace = float(np.trace(r))

    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s

    q = np.array([x, y, z, w], dtype=float)
    q /= np.linalg.norm(q)
    return q


def _quaternion_angular_difference_deg(q1, q2):
    a = np.asarray(q1, dtype=float)
    b = np.asarray(q2, dtype=float)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)

    # q and -q represent the same orientation.
    dot = min(1.0, max(-1.0, abs(float(np.dot(a, b)))))
    return math.degrees(2.0 * math.acos(dot))


def make_orientation_candidates(current_pose, normal_base):
    """
    Make deterministic orientations whose vacuum_tcp +Z axis is exactly
    opposite the measured outward surface normal.

    Roll about that axis is free. Candidate 0 projects the current TCP
    X axis onto the new tangent plane, which preserves the current roll
    as closely as possible.
    """

    normal = _normalize(normal_base, "Surface normal")
    desired_z = -normal

    current_rotation = quaternion_to_matrix(current_pose.pose.orientation)
    current_z = current_rotation @ TOOL_APPROACH_AXIS_LOCAL
    current_z = _normalize(current_z, "Current tool approach axis")

    alignment_dot = min(1.0, max(-1.0, float(np.dot(current_z, desired_z))))
    alignment_error_deg = math.degrees(math.acos(alignment_dot))

    current_q = np.array(
        [
            current_pose.pose.orientation.x,
            current_pose.pose.orientation.y,
            current_pose.pose.orientation.z,
            current_pose.pose.orientation.w,
        ],
        dtype=float,
    )
    current_q /= np.linalg.norm(current_q)

    candidates = []

    # If the tool is already normal to the surface, truly keep the
    # current orientation rather than introducing a pointless rotation.
    if alignment_error_deg <= CURRENT_ORIENTATION_KEEP_TOL_DEG:
        candidates.append((
            "current orientation (already surface-normal)",
            current_q,
        ))

    reference_x = current_rotation[:, 0]
    tangent_x = reference_x - float(np.dot(reference_x, desired_z)) * desired_z

    if np.linalg.norm(tangent_x) < 1e-6:
        reference_y = current_rotation[:, 1]
        tangent_x = reference_y - float(np.dot(reference_y, desired_z)) * desired_z

    if np.linalg.norm(tangent_x) < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0], dtype=float)

        if abs(float(np.dot(fallback, desired_z))) > 0.9:
            fallback = np.array([0.0, 1.0, 0.0], dtype=float)

        tangent_x = fallback - float(np.dot(fallback, desired_z)) * desired_z

    base_x = _normalize(tangent_x, "Surface tangent X")
    base_y = _normalize(np.cross(desired_z, base_x), "Surface tangent Y")

    for roll_deg in ROLL_CANDIDATE_OFFSETS_DEG:
        angle = math.radians(roll_deg)
        c = math.cos(angle)
        s = math.sin(angle)

        x_axis = c * base_x + s * base_y
        y_axis = -s * base_x + c * base_y

        rotation = np.column_stack((x_axis, y_axis, desired_z))
        q = matrix_to_quaternion(rotation)

        label = (
            "surface normal / current-roll"
            if abs(roll_deg) < 1e-9
            else f"surface normal / roll {roll_deg:+.0f} deg"
        )

        # Avoid a duplicate when exact current orientation was kept.
        if candidates:
            if any(
                _quaternion_angular_difference_deg(existing_q, q) < 0.1
                for _, existing_q in candidates
            ):
                continue

        candidates.append((label, q))

    return candidates, alignment_error_deg


# ============================================================
# FAKE RVIZ CONTROLLER
# ============================================================

def send_to_fake_controller(moveit, waypoints_rad, seconds_per_point):
    if not waypoints_rad:
        raise ValueError("RViz trajectory is empty.")

    client = ActionClient(
        moveit,
        FollowJointTrajectory,
        "/joint_trajectory_controller/follow_joint_trajectory",
    )

    if not client.wait_for_server(timeout_sec=10.0):
        raise RuntimeError("Fake joint trajectory controller is not available.")

    goal = FollowJointTrajectory.Goal()
    goal.trajectory = JointTrajectory()
    goal.trajectory.joint_names = list(JOINT_NAMES)

    for index, joints in enumerate(waypoints_rad, start=1):
        point = JointTrajectoryPoint()
        point.positions = list(joints)

        total = seconds_per_point * index
        point.time_from_start.sec = int(total)
        point.time_from_start.nanosec = int(
            (total - int(total)) * 1_000_000_000
        )

        goal.trajectory.points.append(point)

    future = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(moveit, future, timeout_sec=10.0)

    if not future.done():
        raise RuntimeError("Fake controller goal timed out.")

    handle = future.result()

    if handle is None or not handle.accepted:
        raise RuntimeError("Fake controller rejected trajectory.")

    result_future = handle.get_result_async()
    expected_duration = seconds_per_point * len(waypoints_rad)
    timeout = max(30.0, expected_duration + 10.0)

    rclpy.spin_until_future_complete(
        moveit,
        result_future,
        timeout_sec=timeout,
    )

    if not result_future.done():
        raise RuntimeError("Fake controller execution timed out.")

    response = result_future.result()
    if (
        response is None
        or response.status != GoalStatus.STATUS_SUCCEEDED
        or response.result is None
        or response.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL
    ):
        raise RuntimeError(
            "Fake controller did not successfully complete the preview: "
            f"{response!r}"
        )


def _rviz_seconds_per_point(waypoint_count):
    """Keep sparse previews inspectable without changing physical timing."""
    if waypoint_count < 1:
        raise ValueError("RViz trajectory must contain at least one waypoint.")
    return max(
        RVIZ_SECONDS_PER_POINT,
        RVIZ_MIN_PREVIEW_DURATION_S / float(waypoint_count),
    )


def _read_command_with_gui_events(prompt):
    """Read a terminal command without starving the OpenCV window events."""
    input_stream = sys.stdin

    # Keep tests and non-interactive invocations on the normal input path.
    if not input_stream.isatty():
        return input(prompt)

    print(prompt, end="", flush=True)

    while True:
        # OpenCV's HighGUI event pump must keep running while the user decides
        # whether to replay or cancel the RViz preview.
        cv2.waitKey(10)
        readable, _, _ = select.select([input_stream], [], [], 0)

        if readable:
            return input_stream.readline()


def sync_rviz_to_real_state(moveit, current_rad):
    print()
    print("Synchronizing RViz arm to real KUKA state...")

    send_to_fake_controller(
        moveit,
        [current_rad],
        seconds_per_point=1.0,
    )

    print("RVIZ ARM SYNCHRONIZED")


# ============================================================
# COLLISION-AWARE TRANSIT PLAN
# ============================================================

def compute_collision_aware_transit_plan(
    moveit,
    current_rad,
    target_pose,
    allowed_planning_time_s=10.0,
    a1_min_rad=None,
    a6_bounds_rad=None,
):
    """
    Plan directly from the current physical robot state to a Cartesian
    TCP pose goal.

    MoveIt is responsible for choosing a valid IK branch AND a
    collision-free joint-space trajectory. We intentionally do not
    pre-select one IK solution before planning.
    """

    _, raw_waypoints_rad = moveit.plan_to_pose(
        current_rad,
        target_pose,
        allowed_planning_time_s=allowed_planning_time_s,
        a1_min_rad=a1_min_rad,
        a6_bounds_rad=a6_bounds_rad,
    )

    if not raw_waypoints_rad:
        raise RuntimeError(
            "MoveIt returned an empty pose-goal trajectory."
        )

    # Preserve the historical return shape used by the caller.
    # The first value is simply the final MoveIt joint state; planning
    # itself was performed against the Cartesian pose constraint.
    final_rad = list(raw_waypoints_rad[-1])

    return final_rad, raw_waypoints_rad



# ============================================================
# PLAN SELECTION
# ============================================================

def _make_target_pose(position_base, quaternion_xyzw):
    target_pose = PoseStamped()
    target_pose.header.frame_id = "base_link"

    target_pose.pose.position.x = float(position_base[0])
    target_pose.pose.position.y = float(position_base[1])
    target_pose.pose.position.z = float(position_base[2])

    target_pose.pose.orientation.x = float(quaternion_xyzw[0])
    target_pose.pose.orientation.y = float(quaternion_xyzw[1])
    target_pose.pose.orientation.z = float(quaternion_xyzw[2])
    target_pose.pose.orientation.w = float(quaternion_xyzw[3])

    return target_pose


def _trajectory_score(start_deg, waypoints_deg):
    previous = np.asarray(start_deg, dtype=float)
    total_motion = 0.0
    max_step = 0.0

    for waypoint in waypoints_deg:
        waypoint = np.asarray(waypoint, dtype=float)
        delta = np.abs(waypoint - previous)
        total_motion += float(np.sum(delta))
        max_step = max(max_step, float(np.max(delta)))
        previous = waypoint

    final_motion = float(
        np.sum(
            np.abs(np.asarray(waypoints_deg[-1], dtype=float) - np.asarray(start_deg))
        )
    )

    # Favor solutions close to current posture first, while also avoiding
    # unnecessarily long joint paths and large local steps.
    return final_motion + 0.25 * total_motion + 2.0 * max_step


def _outbound_plan_rank(plan):
    a1_start = plan.current_deg[0]
    offsets = [point[0] - a1_start for point in plan.waypoints_deg]
    first_departure = next((offset for offset in offsets if abs(offset) >= A1_DEPARTURE_DEG), 0.0)
    a1_backtracking = sum(max(0.0, before - after) for before, after in zip([0.0, *offsets], offsets))
    return (
        first_departure <= 0.0,
        a1_backtracking >= A1_DEPARTURE_DEG,
        max(0.0, a1_backtracking - A1_DEPARTURE_DEG),
        plan.score,
    )


def pick_pole_tcp_limit(moveit, current_rad):
    pole = moveit.get_world_object("pole")
    if (
        not pole.header.frame_id
        or len(pole.primitives) != 1
        or len(pole.primitive_poses) != 1
        or pole.primitives[0].type != SolidPrimitive.BOX
    ):
        raise RuntimeError("Pick clearance requires a single framed pole box.")
    dimensions = np.asarray(pole.primitives[0].dimensions, dtype=float)
    if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or not (dimensions > 0).all():
        raise RuntimeError("The pole box dimensions are invalid.")
    object_pose, box_pose = pole.pose, pole.primitive_poses[0]
    object_rotation = quaternion_to_matrix(object_pose.orientation)
    box_rotation = object_rotation @ quaternion_to_matrix(box_pose.orientation)
    box_center = object_rotation @ np.array([
        box_pose.position.x, box_pose.position.y, box_pose.position.z,
    ])
    box_center += [object_pose.position.x, object_pose.position.y, object_pose.position.z]
    if pole.header.frame_id != "base_link":
        base = moveit.compute_fk(current_rad, link_name="base_link", frame_id=pole.header.frame_id).pose
        into_base = quaternion_to_matrix(base.orientation).T
        box_center = into_base @ (box_center - [base.position.x, base.position.y, base.position.z])
        box_rotation = into_base @ box_rotation
    pole_min_x = box_center[0] - np.abs(box_rotation[0]) @ (dimensions / 2.0)
    if not math.isfinite(pole_min_x):
        raise RuntimeError("The pole box pose is invalid.")
    return float(pole_min_x - PICK_POLE_CLEARANCE_M)


def validate_pick_tcp_x(pose, maximum_x):
    tcp_x = pose.pose.position.x
    if not math.isfinite(tcp_x) or tcp_x > maximum_x:
        raise RuntimeError(f"Pick path is too close to the pole (TCP X={tcp_x:.3f} m, limit {maximum_x:.3f} m).")


def _is_worth_extended_search(exc, planner_request_active):
    """Only extend no-route search when there is evidence more search may help."""
    if planner_request_active and isinstance(exc, TimeoutError):
        return True

    if planner_request_active:
        result = getattr(exc, "result", None)
        error_code = getattr(result, "error_code", None)
        if getattr(error_code, "val", None) == MoveItErrorCodes.TIMED_OUT:
            return True

    return (
        isinstance(exc, RuntimeError)
        and str(exc).startswith("Dense collision validation failed at")
    )


def _trajectory_fingerprint(waypoints_deg):
    """Stable geometry-only signature for deduplicating MoveIt responses."""
    quantized = tuple(
        tuple(round(float(value), 4) for value in waypoint)
        for waypoint in waypoints_deg
    )
    payload = repr(quantized).encode("ascii")
    return hashlib.sha256(payload).hexdigest()[:12]


def _validate_final_pose_against_surface(
    moveit,
    waypoints_rad,
    target_pose,
    surface_normal_base,
):
    """
    Verify that the final validated joint waypoint still lands at the
    requested 20 mm approach position and keeps the vacuum axis normal
    to the measured plane.
    """

    final_pose = moveit.compute_fk(waypoints_rad[-1])

    target_position = np.array(
        [
            target_pose.pose.position.x,
            target_pose.pose.position.y,
            target_pose.pose.position.z,
        ],
        dtype=float,
    )
    final_position = np.array(
        [
            final_pose.pose.position.x,
            final_pose.pose.position.y,
            final_pose.pose.position.z,
        ],
        dtype=float,
    )

    position_error_m = float(np.linalg.norm(final_position - target_position))

    final_rotation = quaternion_to_matrix(final_pose.pose.orientation)
    final_tool_axis = _normalize(
        final_rotation @ TOOL_APPROACH_AXIS_LOCAL,
        "Final tool approach axis",
    )
    desired_tool_axis = -_normalize(
        surface_normal_base,
        "Surface normal",
    )

    dot = min(1.0, max(-1.0, float(np.dot(final_tool_axis, desired_tool_axis))))
    axis_error_deg = math.degrees(math.acos(dot))

    # These are verification tolerances, not planning targets. The IK
    # solution should normally be much tighter than this.
    if position_error_m > 0.010:
        raise RuntimeError(
            "Final FK verification failed: TCP is "
            f"{position_error_m * 1000.0:.1f} mm from the requested target."
        )

    if axis_error_deg > 5.0:
        raise RuntimeError(
            "Final FK verification failed: vacuum approach axis is "
            f"{axis_error_deg:.2f} deg away from the surface normal."
        )

    return position_error_m, axis_error_deg


def plan_surface_target(
    real_state,
    moveit,
    config,
    surface,
    source,
    contact_spec=None,
):
    approach = surface.approach_point_base

    print()
    print("========================================")
    print("SURFACE TARGET")
    print(f"Source: {source}")
    print(f"Pixel: {surface.pixel_u}, {surface.pixel_v}")
    print(
        "Surface XYZ [m]: "
        f"{surface.surface_point_base[0]:.6f} "
        f"{surface.surface_point_base[1]:.6f} "
        f"{surface.surface_point_base[2]:.6f}"
    )
    print(
        "Surface normal:  "
        f"{surface.normal_base[0]:+.5f} "
        f"{surface.normal_base[1]:+.5f} "
        f"{surface.normal_base[2]:+.5f}"
    )
    print(
        f"Approach ({APPROACH_DISTANCE_M * 1000.0:.0f} mm) XYZ [m]: "
        f"{approach[0]:.6f} {approach[1]:.6f} {approach[2]:.6f}"
    )
    print(
        "Plane quality: "
        f"RMS={surface.plane_rms_m * 1000.0:.2f} mm, "
        f"inliers={surface.inlier_count}/{surface.raw_count} "
        f"({surface.inlier_ratio * 100.0:.0f}%), "
        f"planarity={surface.planarity_ratio:.3f}"
    )
    print(
        "Temporal depth stability: "
        f"frames={surface.temporal_valid_frames}/"
        f"{surface.temporal_total_frames}, "
        f"half-normal median_dev="
        f"{surface.normal_median_deviation_deg:.2f} deg, "
        f"p90_dev={surface.normal_p90_deviation_deg:.2f} deg"
    )
    print("========================================")

    print()
    print("Checking Cartesian target safety...")

    if not is_target_safe(
        float(approach[0]),
        float(approach[1]),
        float(approach[2]),
        verbose=True,
    ):
        raise ValueError("Approach target rejected by safety limits.")

    current_deg = real_state.get_joints()
    validate_joint_safety(current_deg, "Measured HOME start state")
    max_home_error = max(
        abs(actual - home)
        for actual, home in zip(current_deg, HOME_JOINTS_DEG)
    )
    if max_home_error > PHYSICAL_START_STATE_TOLERANCE_DEG:
        raise RuntimeError(
            "HOME -> TARGET -> HOME requires the measured start at HOME: "
            f"maximum joint error {max_home_error:.3f} deg exceeds "
            f"{PHYSICAL_START_STATE_TOLERANCE_DEG:.3f} deg. "
            "No automatic motion to HOME is performed."
        )
    current_rad = deg_to_rad(current_deg)

    print()
    print("REAL physical KUKA joints:")
    print("  " + format_joints(current_deg))

    current_pose = moveit.compute_fk(current_rad)
    a1_floor = current_deg[0]
    a6_bounds_rad = deg_to_rad(pick_a6_bounds_deg(current_deg[5]))
    tcp_max_x = pick_pole_tcp_limit(moveit, current_rad)
    validate_pick_tcp_x(current_pose, tcp_max_x)

    print()
    print(
        "Current physical TCP: "
        f"X={current_pose.pose.position.x:.4f} "
        f"Y={current_pose.pose.position.y:.4f} "
        f"Z={current_pose.pose.position.z:.4f} m"
    )

    candidates, current_alignment_error_deg = make_orientation_candidates(
        current_pose,
        surface.normal_base,
    )

    print()
    print(
        "Surface-normal orientation planning "
        f"(current approach-axis error {current_alignment_error_deg:.1f} deg)..."
    )

    valid_plans = []
    rejected = []
    planning_deadline = time.monotonic() + MAX_TARGET_PLANNING_BUDGET_S
    timeout_extension_used = False
    optional_route_attempts_used = 0
    optional_route_deadline = None

    for index, (label, quaternion) in enumerate(candidates, start=1):
        target_pose = _make_target_pose(approach, quaternion)

        try:
            seen_path_fingerprints = set()
            planner_request_active = False

            def request_safe_candidate(allowed_planning_time_s, use_positive_start=False):
                nonlocal planner_request_active

                start_rad = current_rad
                prefix = []
                if use_positive_start:
                    start_deg = list(current_deg)
                    start_deg[0] += A1_PREFERRED_START_DEG
                    validate_joint_safety(start_deg, "Preferred A1 start state")
                    start_rad = deg_to_rad(start_deg)
                    prefix = [start_rad]
                planner_request_active = True
                _, raw_waypoints_rad = compute_collision_aware_transit_plan(
                    moveit,
                    start_rad,
                    target_pose,
                    allowed_planning_time_s=allowed_planning_time_s,
                    a1_min_rad=current_rad[0],
                    a6_bounds_rad=a6_bounds_rad,
                )
                planner_request_active = False

                normalized_waypoints_deg = validate_planned_waypoints(
                    current_deg,
                    [*prefix, *raw_waypoints_rad],
                    config.max_single_command_delta_deg,
                )

                original_waypoint_count = len(normalized_waypoints_deg)
                normalized_waypoints_deg = remove_collinear_waypoints(
                    current_deg,
                    normalized_waypoints_deg,
                )
                validate_pick_a1(a1_floor, normalized_waypoints_deg)
                validate_pick_a6(current_deg[5], current_deg[5], normalized_waypoints_deg)
                removed_waypoint_count = (
                    original_waypoint_count - len(normalized_waypoints_deg)
                )
                print(
                    "    Exact-path collinear reduction: "
                    f"{original_waypoint_count} -> "
                    f"{len(normalized_waypoints_deg)} waypoints "
                    f"({removed_waypoint_count} redundant samples removed)."
                )

                path_fingerprint = _trajectory_fingerprint(
                    normalized_waypoints_deg
                )
                if path_fingerprint in seen_path_fingerprints:
                    raise RuntimeError(
                        "MoveIt returned a duplicate joint path "
                        f"(signature {path_fingerprint}); skipping its "
                        "dense validation."
                    )
                seen_path_fingerprints.add(path_fingerprint)
                print(
                    f"    Unique joint path signature: {path_fingerprint}"
                )

                dense_validation_waypoints_deg = (
                    densify_and_validate_collision_free(
                        moveit,
                        current_deg,
                        normalized_waypoints_deg,
                        max_joint_step_deg=0.5,
                        validate_sample=lambda joints: validate_pick_tcp_x(
                            moveit.compute_fk(deg_to_rad(joints)), tcp_max_x,
                        ),
                    )
                )
                print(
                    "    Dense collision validation passed with "
                    f"{len(dense_validation_waypoints_deg)} sampled states; "
                    f"physical/RViz execution retains the "
                    f"{len(normalized_waypoints_deg)} MoveIt waypoints."
                )

                # Dense samples exist only to prove that the path between
                # MoveIt waypoints is collision-free. Sending every 0.5-degree
                # sample as a separate KRL PTP command forced a full stop and
                # settle at each sample. Keep the normalized MoveIt path as
                # the frozen preview/execution command sequence instead.
                waypoints_deg = [
                    list(point)
                    for point in normalized_waypoints_deg
                ]
                waypoints_rad = [deg_to_rad(point) for point in waypoints_deg]
                position_error_m, axis_error_deg = (
                    _validate_final_pose_against_surface(
                        moveit,
                        waypoints_rad,
                        target_pose,
                        surface.normal_base,
                    )
                )
                score = (
                    _trajectory_score(current_deg, waypoints_deg)
                    + position_error_m * 10000.0
                )

                return PlannedMotion(
                    source=source,
                    surface=surface,
                    current_deg=current_deg,
                    current_rad=current_rad,
                    target_pose=target_pose,
                    waypoints_deg=waypoints_deg,
                    waypoints_rad=waypoints_rad,
                    orientation_label=label,
                    score=score,
                ), position_error_m, axis_error_deg

            best_candidate = None
            last_path_error = None
            path_attempt = 0
            max_path_attempts = MAX_PATH_ATTEMPTS

            while path_attempt < max_path_attempts:
                remaining_budget_s = planning_deadline - time.monotonic()
                if remaining_budget_s <= 0.0:
                    last_path_error = TimeoutError(
                        "Per-target planning budget exhausted after "
                        f"{MAX_TARGET_PLANNING_BUDGET_S:.0f}s"
                        + (
                            f" plus {PLANNER_TIMEOUT_EXTENSION_S:.0f}s "
                            "timeout extension"
                            if timeout_extension_used else ""
                        )
                        + "."
                    )
                    print(f"    {last_path_error}")
                    break

                path_attempt += 1
                request_planning_time_s = min(PICK_PLANNING_REQUEST_S, remaining_budget_s)
                print(
                    f"    MoveIt path attempt "
                    f"{path_attempt}/{max_path_attempts} "
                    f"(request budget {request_planning_time_s:.1f}s)..."
                )
                try:
                    candidate, position_error_m, axis_error_deg = (
                        request_safe_candidate(request_planning_time_s)
                    )
                    print(
                        f"    Path attempt {path_attempt}: "
                        f"SAFETY VALIDATION PASS (score={candidate.score:.1f})"
                    )
                    best_candidate = candidate
                    break
                except Exception as path_exc:
                    last_path_error = path_exc
                    print(
                        f"    Path attempt {path_attempt}: "
                        f"rejected: {path_exc}"
                    )

                    worthwhile = _is_worth_extended_search(
                        path_exc,
                        planner_request_active,
                    )
                    if (
                        not timeout_extension_used
                        and worthwhile
                        and best_candidate is None
                    ):
                        timeout_extension_used = True
                        planning_deadline += PLANNER_TIMEOUT_EXTENSION_S
                        max_path_attempts += MAX_TIMEOUT_EXTRA_ATTEMPTS
                        print(
                            "    Extending search once by "
                            f"{PLANNER_TIMEOUT_EXTENSION_S:.0f}s because "
                            "the planner timed out or produced a path rejected "
                            "by dense collision validation."
                        )

                    if path_attempt >= max_path_attempts:
                        break

            if best_candidate is None:
                attempts_made = path_attempt
                detail = f" Last rejection: {last_path_error}" if last_path_error else ""
                raise RuntimeError(
                    f"No safe route found after {attempts_made} planning "
                    f"attempts.{detail}"
                ) from last_path_error

            print(
                f"  [{index}] FIRST SAFE ROUTE  {label}  "
                f"waypoints={len(best_candidate.waypoints_deg)} "
                f"score={best_candidate.score:.1f}  "
                f"FKerr={position_error_m * 1000.0:.1f}mm  "
                f"normal_err={axis_error_deg:.2f}deg"
            )

            valid_plans.append(best_candidate)
            # Preserve the first validated route while trying one bounded alternative.
            if (
                optional_route_attempts_used < MAX_OPTIONAL_ROUTE_ATTEMPTS
            ):
                if optional_route_deadline is None:
                    optional_route_deadline = (
                        time.monotonic() + OPTIONAL_ROUTE_SEARCH_BUDGET_S
                    )
                remaining_optional_s = (
                    optional_route_deadline - time.monotonic()
                )
                if remaining_optional_s > 0.0:
                    optional_route_attempts_used += 1
                    optional_planning_time_s = min(
                        PICK_PLANNING_REQUEST_S,
                        remaining_optional_s,
                    )
                    print(
                        "    Optional shorter-route search "
                        f"{optional_route_attempts_used}/"
                        f"{MAX_OPTIONAL_ROUTE_ATTEMPTS} "
                        f"({optional_planning_time_s:.1f}s; safe route retained)."
                    )
                    try:
                        departure_rank, backtracking, _, _ = _outbound_plan_rank(best_candidate)
                        use_positive_start = departure_rank or backtracking
                        candidate, candidate_position_error_m, candidate_axis_error_deg = (
                            request_safe_candidate(optional_planning_time_s, use_positive_start)
                        )
                        valid_plans.append(candidate)
                        print(
                            "    Optional route passed all safety checks: "
                            f"score={candidate.score:.1f}"
                        )
                        if _outbound_plan_rank(candidate) < _outbound_plan_rank(best_candidate):
                            print(
                                "    Optional route ranks better by A1 departure and joint travel."
                            )
                            best_candidate = candidate
                            position_error_m = candidate_position_error_m
                            axis_error_deg = candidate_axis_error_deg
                        else:
                            print(
                                "    Optional route did not improve the preference; "
                                "keeping the first safe route."
                            )
                    except Exception as optional_exc:
                        print(
                            "    Optional route search stopped; keeping the "
                            f"first safe route ({optional_exc})."
                        )

            print(
                f"  [{index}] PASS  {label}  "
                f"waypoints={len(best_candidate.waypoints_deg)} "
                f"score={best_candidate.score:.1f}  "
                f"FKerr={position_error_m * 1000.0:.1f}mm  "
                f"normal_err={axis_error_deg:.2f}deg"
            )

        except Exception as exc:
            rejected.append((label, str(exc)))
            print(f"  [{index}] reject {label}: {exc}")

    if not valid_plans:
        summary = "; ".join(
            f"{label}: {reason}"
            for label, reason in rejected[:3]
        )
        raise RuntimeError(
            "No safe/reachable surface-normal orientation produced a "
            f"complete collision-aware MoveIt transit plan. {summary}"
        )

    valid_plans.sort(key=_outbound_plan_rank)
    best = valid_plans[0]
    contact = None
    if contact_spec is not None:
        print()
        print("BUILDING STRICTLY AXIAL CONTACT SEGMENT...")
        contact_error = None
        for candidate in valid_plans:
            try:
                contact = build_validated_axial_contact_segment(
                    moveit=moveit,
                    start_deg=candidate.waypoints_deg[-1],
                    target_pose=candidate.target_pose,
                    surface_point_base=candidate.surface.surface_point_base,
                    outward_normal_base=candidate.surface.normal_base,
                    max_driver_delta_deg=config.max_single_command_delta_deg,
                    spec=contact_spec,
                    a1_floor_deg=a1_floor,
                    home_a6_deg=current_deg[5],
                    validate_tcp=lambda pose: validate_pick_tcp_x(pose, tcp_max_x),
                )
            except (RuntimeError, ValueError, TimeoutError) as exc:
                contact_error = exc
                print(f"  Contact route rejected: {exc}")
                continue
            best = candidate
            break
        if contact is None:
            raise RuntimeError(f"No validated axial contact route: {contact_error}") from contact_error

    print()
    print("SELECTED SAFE TARGET PLAN")
    print(f"  Orientation: {best.orientation_label}")
    print(f"  Target-leg waypoints: {len(best.waypoints_deg)}")
    print("  Target joints:")
    print("    " + format_joints(best.waypoints_deg[-1]))

    # --------------------------------------------------------
    # RETURN TO HOME USING THE EXACT VALIDATED OUTBOUND PATH
    # --------------------------------------------------------
    #
    # The measured start has been checked against HOME. The outbound trajectory
    # has already passed MoveIt planning, joint-limit validation and dense
    # collision validation. Returning along the same states in reverse
    # avoids unnecessary re-planning and preserves the validated route.
    # Dense validation checks the measured start and its first segment, but
    # does not guarantee that the returned list contains the start itself.
    # Include it explicitly so reversal ends at the exact measured start.
    outbound_waypoints_deg = [list(best.current_deg)] + list(best.waypoints_deg)
    outbound_waypoints_rad = [list(best.current_rad)] + list(best.waypoints_rad)

    axial_insert_deg = []
    axial_retract_deg = []
    if contact is not None:
        axial_insert_deg = contact.insertion_waypoints_deg
        axial_retract_deg = contact.retract_waypoints_deg
        best.contact_validation = {
            "dense_state_count": contact.dense_state_count,
            "max_lateral_deviation_m": contact.max_lateral_deviation_m,
            "max_axis_error_deg": contact.max_axis_error_deg,
            "final_axial_travel_m": contact.final_axial_travel_m,
            "spec": contact.spec.to_dict(),
        }
        print(
            "AXIAL CONTACT VALIDATION PASS: "
            f"travel={contact.final_axial_travel_m*1000:.1f} mm, "
            f"max lateral={contact.max_lateral_deviation_m*1000:.2f} mm, "
            f"max axis error={contact.max_axis_error_deg:.2f} deg"
        )

    return_waypoints_deg = list(reversed(outbound_waypoints_deg))
    return_waypoints_rad = list(reversed(outbound_waypoints_rad))

    best.phases_deg = {
        "transit_outbound": [list(point) for point in outbound_waypoints_deg],
        "axial_insert": [list(point) for point in axial_insert_deg],
        "axial_retract": [list(point) for point in axial_retract_deg],
        "transit_return": [list(point) for point in return_waypoints_deg],
    }

    best.waypoints_deg = (
        outbound_waypoints_deg
        + axial_insert_deg
        + axial_retract_deg
        + return_waypoints_deg
    )

    best.waypoints_rad = [deg_to_rad(point) for point in best.waypoints_deg]
    validate_pick_a1(a1_floor, best.waypoints_deg)
    validate_pick_a6(current_deg[5], current_deg[5], best.waypoints_deg)
    best.route_validation = {
        "a1_floor_deg": a1_floor,
        "a6_max_delta_deg": PICK_A6_MAX_DELTA_DEG,
        "pole_separation_m": PICK_POLE_CLEARANCE_M,
        "tcp_max_x_m": tcp_max_x,
    }

    print()
    print("TARGET -> HOME USES EXACT REVERSE OF VALIDATED OUTBOUND PATH")
    print(f"  Outbound waypoints: {len(outbound_waypoints_deg)}")
    print(f"  Axial insert:       {len(axial_insert_deg)}")
    print(f"  Axial retract:      {len(axial_retract_deg)}")
    print(f"  Return waypoints:   {len(return_waypoints_deg)}")
    print(f"  Total sequence:     {len(best.waypoints_deg)}")
    print("  Final HOME joints:")
    print("    " + format_joints(best.waypoints_deg[-1]))

    return best


# ============================================================
# RVIZ -> APPROVAL -> PHYSICAL EXECUTION
# ============================================================

def preview_and_maybe_execute(
    plan,
    real_state,
    motion_kuka,
    moveit,
    execute_enabled,
):
    """
    Preview one frozen, already-validated trajectory and allow the user
    to replay or execute that EXACT trajectory.

    R:
        Replays the same frozen RViz trajectory. No re-planning.

    E:
        In --execute mode only, re-checks the physical start state and
        sends the same frozen validated waypoints to the real KUKA.
        No re-planning.

    C:
        Cancels this target, re-syncs RViz to the measured physical
        robot, and returns to the camera for another click.

    After successful physical execution this plan is finished and cannot
    be executed again. Control returns to the camera so the next click is
    planned from a newly measured physical robot state.
    """

    def play_exact_rviz_preview(is_replay=False):
        print()

        if is_replay:
            print("REPLAYING EXACT SAME VALIDATED TRAJECTORY IN RVIZ...")
        else:
            print("Previewing the EXACT validated trajectory in RViz...")

        # Always reset fake hardware to the physical state from which this
        # frozen plan was generated before replaying it.
        #
        # This prevents an R command from trying to replay while RViz fake
        # hardware is still sitting at the previous preview endpoint.
        sync_rviz_to_real_state(
            moveit,
            plan.current_rad,
        )

        send_to_fake_controller(
            moveit,
            plan.waypoints_rad,
            seconds_per_point=_rviz_seconds_per_point(
                len(plan.waypoints_rad)
            ),
        )

        print()
        print("========================================")

        if is_replay:
            print("RVIZ REPLAY COMPLETE")
        else:
            print("RVIZ PREVIEW COMPLETE")

        print("Target safety:       PASS")
        print("MoveIt collisions:   PASS")
        print("Joint limits/buffer: PASS")
        print("Joint wrap normalization: PASS")
        print("PHYSICAL ROBOT HAS NOT MOVED")
        print("========================================")


    # --------------------------------------------------------
    # INITIAL AUTOMATIC PREVIEW
    # --------------------------------------------------------
    play_exact_rviz_preview(is_replay=False)

    # RViz-only is an inspection loop: after the validated HOME -> TARGET ->
    # HOME preview, immediately return to the camera. Terminal input here made
    # the camera appear stuck when its terminal was not visible. Physical mode
    # retains its explicit replay/execute/cancel approval prompt below.
    if not execute_enabled:
        print("RVIZ-only preview finished; ready for the next camera click.")
        return


    # --------------------------------------------------------
    # FROZEN-PLAN APPROVAL / REPLAY LOOP
    # --------------------------------------------------------
    while True:
        print()

        if execute_enabled:
            print("R + ENTER = replay EXACT SAME RViz trajectory")
            print("E + ENTER = execute EXACT SAME trajectory on physical KUKA")
            print("C + ENTER = cancel this target and return to camera")

            command = _read_command_with_gui_events(
                "Command [R / E / C]: "
            ).strip().lower()

        else:
            print("R + ENTER = replay EXACT SAME RViz trajectory")
            print("C + ENTER = finish this target and return to camera")
            print("Physical execution is disabled in RViz-only mode.")

            command = _read_command_with_gui_events(
                "Command [R / C]: "
            ).strip().lower()


        # ----------------------------------------------------
        # R = EXACT RVIZ REPLAY
        # ----------------------------------------------------
        if command == "r":
            play_exact_rviz_preview(is_replay=True)
            continue


        # ----------------------------------------------------
        # C = CANCEL / FINISH THIS TARGET
        # ----------------------------------------------------
        if command in ("c", "q"):
            print()
            print("TARGET CANCELLED / FINISHED")
            print("No physical motion commanded.")

            latest_deg = real_state.get_joints()

            sync_rviz_to_real_state(
                moveit,
                deg_to_rad(latest_deg),
            )

            print()
            print("READY FOR NEXT CAMERA CLICK")
            return


        # ----------------------------------------------------
        # E = PHYSICAL EXECUTION
        # ----------------------------------------------------
        if command == "e":
            if not execute_enabled:
                print()
                print(
                    "E is unavailable: this process was started "
                    "without --execute."
                )
                print("Use R to replay or C to return to the camera.")
                continue

            if motion_kuka is None:
                raise RuntimeError(
                    "Physical execution enabled without a "
                    "KUKA motion connection."
                )

            # Approval applies ONLY to the already-previewed frozen
            # trajectory. There is deliberately no re-planning here.
            #
            # PCMOVELIVE calls EKI_Open only once. Closing this TCP session
            # makes the controller stop listening until its KRL program is
            # restarted, so the same keepalive-protected session is retained
            # for the entire Cam-to-Move process.
            print()
            if not motion_kuka.connected:
                raise RuntimeError(
                    "Persistent KUKA motion connection is not available. "
                    "Physical execution is blocked; restart PCMOVELIVE and "
                    "then restart Cam-to-Move."
                )
            print("PERSISTENT KUKA MOTION CONNECTION ACTIVE")

            actual_now = real_state.get_joints()

            print()
            print("Re-checking physical start state before execution...")

            for axis, (planned_start, actual) in enumerate(
                zip(plan.current_deg, actual_now),
                start=1,
            ):
                difference = abs(actual - planned_start)

                if difference > PHYSICAL_START_STATE_TOLERANCE_DEG:
                    raise RuntimeError(
                        "Robot moved after planning: "
                        f"A{axis} changed by {difference:.3f} deg. "
                        "Approved trajectory is stale; execution blocked."
                    )

            print("Physical start state unchanged.")
            print()
            print("========================================")
            print("PHYSICAL EXECUTION STARTING")
            print("Executing EXACT SAME validated waypoints")
            print("that were previewed in RViz.")
            print("========================================")

            actual_deg = execute_waypoints(
                motion_kuka,
                plan.waypoints_deg,
            )

            home_errors_deg = [
                abs(actual - requested)
                for actual, requested
                in zip(actual_deg, HOME_JOINTS_DEG)
            ]
            max_home_error_deg = max(home_errors_deg)

            print()
            print("========================================")
            print("PHYSICAL SEQUENCE COMPLETE")
            print("Actual joints:")
            print("  " + format_joints(actual_deg))
            print(
                "Final HOME joint error: "
                f"{max_home_error_deg:.3f} deg max"
            )

            if max_home_error_deg > 0.5:
                raise RuntimeError(
                    "Physical sequence finished away from HOME: "
                    f"maximum joint error {max_home_error_deg:.3f} deg."
                )

            print("FINAL HOME VERIFIED")
            print("========================================")
            print("PHYSICAL MOVE COMPLETE")
            print("Actual joints:")
            print("  " + format_joints(actual_deg))
            print("========================================")

            # RViz must now reflect measured physical reality, not merely
            # the nominal endpoint of the frozen trajectory.
            sync_rviz_to_real_state(
                moveit,
                deg_to_rad(actual_deg),
            )

            print()
            print("THIS APPROVED PLAN IS NOW FINISHED.")
            print("READY FOR NEXT CAMERA CLICK.")
            print(
                "The next click will read fresh $AXIS_ACT and create "
                "a completely new validated trajectory."
            )

            return


        # ----------------------------------------------------
        # UNKNOWN COMMAND
        # ----------------------------------------------------
        print()
        print(
            f"Unknown command {command!r}. "
            "No physical motion commanded."
        )



# ============================================================
# PROCESS A PIXEL TARGET
# ============================================================

def process_pixel_target(
    target,
    camera,
    real_state,
    motion_kuka,
    moveit,
    config,
    execute_enabled,
):
    print()
    print(
        f"Collecting {TEMPORAL_FRAME_COUNT} fresh aligned depth frames "
        "for surface-normal confidence..."
    )

    depth_frames = []
    deadline = time.monotonic() + DEPTH_COLLECTION_TIMEOUT_S

    while len(depth_frames) < TEMPORAL_FRAME_COUNT:
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0.0:
            raise RealSenseCaptureError(
                "Timed out collecting 12 valid aligned RealSense depth frames "
                f"within {DEPTH_COLLECTION_TIMEOUT_S:.1f}s."
            )

        aligned_frames = camera.next_aligned_frames(
            timeout_ms=max(1, min(1000, int(remaining_s * 1000)))
        )
        if aligned_frames is None:
            continue

        depth_frame = aligned_frames.get_depth_frame()

        if depth_frame:
            depth_frames.append(depth_frame)

    surface = estimate_surface_target(
        depth_frames,
        camera.intrinsics,
        target.u,
        target.v,
    )

    plan = plan_surface_target(
        real_state=real_state,
        moveit=moveit,
        config=config,
        surface=surface,
        source=target.source,
    )

    preview_and_maybe_execute(
        plan=plan,
        real_state=real_state,
        motion_kuka=motion_kuka,
        moveit=moveit,
        execute_enabled=execute_enabled,
    )


# ============================================================
# MAIN
# ============================================================

def main():
    global pending_target, ui_status

    parser = argparse.ArgumentParser(
        description=(
            "RealSense pixel target -> local point-cloud plane -> "
            "surface-normal orientation -> MoveIt safety -> RViz preview -> "
            "optional user-approved KUKA execution"
        )
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help=(
            "Open the physical KUKA motion connection. Even with this flag, "
            "every motion still requires an explicit E after RViz preview."
        ),
    )
    parser.add_argument(
        "--recovery",
        action="store_true",
        help=(
            "Plan one recovery from the measured physical state to HOME "
            "without opening the camera loop."
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # SAFETY BOOT GATE
    # --------------------------------------------------------
    print()
    print("Checking complete safety system...")

    safety_result = subprocess.run(
        [
            sys.executable,
            str(Path.home() / "safety_check.py"),
        ]
    )

    if safety_result.returncode != 0:
        raise SystemExit(
            "SAFETY SYSTEM NOT READY - CLICK-TO-MOVE BLOCKED"
        )

    print()
    print("SAFETY SYSTEM VERIFIED")

    # --------------------------------------------------------
    # MODE + STATE
    # --------------------------------------------------------
    if args.execute:
        print("*** PHYSICAL-ENABLED MODE ***")
        print("Each motion still requires RViz preview + explicit E approval.")
    else:
        print("*** RVIZ-ONLY MODE ***")
        print("EthernetKRL motion connection will not be opened.")

    real_state = RealKukaState()
    joints = real_state.get_joints()

    print()
    print("$AXIS_ACT READ SUCCESS")
    print("  " + format_joints(joints))

    # --------------------------------------------------------
    # CAMERA
    # --------------------------------------------------------
    print()
    print("Starting RealSense...")
    camera = RealSenseCamera(CAMERA_SERIAL)

    # --------------------------------------------------------
    # ROS / MOVEIT
    # --------------------------------------------------------
    rclpy.init()
    moveit = MoveItBridge()

    # Safety limits are sourced only from safety_limits.py and are also
    # passed to the hardware driver as a final defense-in-depth gate.
    config = KukaConfig(
        joint_limits_deg=SAFE_JOINT_LIMITS_DEG,
    )
    motion_kuka = None

    try:
        moveit.wait_for_services()

        if args.execute:
            print()
            print("Opening persistent KUKA motion connection...")
            motion_kuka = KukaClient(config)
            motion_kuka.connect()
            print("PERSISTENT KUKA MOTION CONNECTION ACTIVE")
            print("Physical execution enabled.")
            print("The connection remains open until Cam-to-Move exits.")
        else:
            print()
            print("RVIZ MODE READY - no physical motion socket opened.")

        if args.recovery:
            print()
            print("RECOVERY-ONLY MODE: camera loop disabled")
            recovery_plan = plan_recovery_to_home(
                real_state=real_state,
                moveit=moveit,
                config=config,
            )
            preview_and_maybe_execute(
                plan=recovery_plan,
                real_state=real_state,
                motion_kuka=motion_kuka,
                moveit=moveit,
                execute_enabled=args.execute,
            )
            return

        window_name = "KUKA Surface Click To Move"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)

        print()
        print("Camera window ready.")
        print("LEFT CLICK = choose surface point")
        print("H = recovery: plan measured state -> HOME")
        print("Q = quit")
        print()
        print(
            "A click is only accepted if its surrounding 3D points form "
            "a reliable local plane."
        )
        print(
            "The vacuum orientation is derived from that plane normal; "
            "the approach target is 20 mm away from the surface."
        )

        last_selected_pixel = None

        while True:
            try:
                frames = camera.next_aligned_frames(timeout_ms=5000)
            except RealSenseCaptureError as exc:
                ui_status = f"Camera stopped: {exc}"
                print(f"CAMERA STOPPED: {exc}")
                if "image" in locals():
                    cv2.putText(
                        image,
                        ui_status[:82],
                        (15, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (0, 0, 255),
                        2,
                    )
                    cv2.imshow(window_name, image)
                    cv2.waitKey(1500)
                break

            if frames is None:
                continue

            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()

            if not depth_frame or not color_frame:
                continue

            image = np.asanyarray(color_frame.get_data()).copy()

            mode_text = "PHYSICAL ENABLED" if args.execute else "RVIZ ONLY"
            cv2.putText(
                image,
                mode_text,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            target = None
            if pending_target is not None:
                target = pending_target
                pending_target = None
                last_selected_pixel = (target.u, target.v)
                ui_status = (
                    f"Processing: click ({target.u}, {target.v}); "
                    "planning and preview..."
                )

            status_color = (0, 220, 0)
            if ui_status.startswith("Rejected:"):
                status_color = (0, 0, 255)
            elif ui_status.startswith("Processing:"):
                status_color = (0, 220, 255)
            cv2.putText(
                image,
                ui_status[:82],
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                status_color,
                2,
            )

            if last_selected_pixel is not None:
                cv2.circle(image, last_selected_pixel, 6, (255, 255, 255), 2)

            cv2.imshow(window_name, image)

            if target is not None:
                cv2.waitKey(1)

                try:
                    process_pixel_target(
                        target=target,
                        camera=camera,
                        real_state=real_state,
                        motion_kuka=motion_kuka,
                        moveit=moveit,
                        config=config,
                        execute_enabled=args.execute,
                    )
                    if not args.execute:
                        ui_status = "RViz preview passed - ready for the next click"

                except RealSenseCaptureError as exc:
                    ui_status = f"Camera stopped: {exc}"
                    print(f"CAMERA STOPPED: {exc}")
                    cv2.putText(
                        image,
                        ui_status[:82],
                        (15, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (0, 0, 255),
                        2,
                    )
                    cv2.imshow(window_name, image)
                    cv2.waitKey(1500)
                    break

                except Exception as exc:
                    ui_status = f"Rejected: {type(exc).__name__}: {exc}"
                    print()
                    print("========================================")
                    print("TARGET REJECTED / PLANNING FAILED")
                    print(f"{type(exc).__name__}: {exc}")
                    print("NO PHYSICAL MOTION COMMANDED")
                    print("========================================")

                    # After any failure, restore RViz to measured reality.
                    try:
                        latest = real_state.get_joints()
                        sync_rviz_to_real_state(moveit, deg_to_rad(latest))
                    except Exception as sync_exc:
                        print(f"RViz re-sync warning: {sync_exc}")

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("h"), ord("H")):
                try:
                    recovery_plan = plan_recovery_to_home(
                        real_state=real_state,
                        moveit=moveit,
                        config=config,
                    )
                    preview_and_maybe_execute(
                        plan=recovery_plan,
                        real_state=real_state,
                        motion_kuka=motion_kuka,
                        moveit=moveit,
                        execute_enabled=args.execute,
                    )
                    ui_status = "Recovery finished - physical state re-read"
                except Exception as exc:
                    ui_status = f"Recovery rejected: {type(exc).__name__}: {exc}"
                    print()
                    print("========================================")
                    print("RECOVERY REJECTED / NO PHYSICAL MOTION")
                    print(f"{type(exc).__name__}: {exc}")
                    print("========================================")
                    try:
                        latest = real_state.get_joints()
                        sync_rviz_to_real_state(moveit, deg_to_rad(latest))
                    except Exception as sync_exc:
                        print(f"RViz re-sync warning: {sync_exc}")

            if key in (ord("q"), ord("Q")):
                break

    finally:
        if motion_kuka is not None:
            try:
                motion_kuka.close()
            except Exception:
                pass

        try:
            real_state.close()
        except Exception:
            pass

        try:
            camera.close()
        except Exception:
            pass

        cv2.destroyAllWindows()
        moveit.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
