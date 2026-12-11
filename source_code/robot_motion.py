#!/usr/bin/env python3

import argparse
import math
import sys
from typing import List, Sequence, Tuple

import rclpy
from rclpy.node import Node

from moveit_msgs.msg import (
    Constraints,
    JointConstraint,
    PositionConstraint,
    OrientationConstraint,
    MoveItErrorCodes,
    PlanningSceneComponents,
)
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.srv import (
    GetPositionFK,
    GetPositionIK,
    GetMotionPlan,
    GetPlanningScene,
    GetStateValidity,
)

from kuka_client import KukaClient, KukaConfig, format_joints
from safety_limits import (
    SAFE_JOINT_LIMITS_DEG,
    is_target_safe,
    validate_joint_safety,
)


JOINT_NAMES = [
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
]

PLANNING_GROUP = "manipulator"
BASE_FRAME = "base_link"
TCP_LINK = "vacuum_tcp"

MAX_CARTESIAN_OFFSET_M = 0.050
SERVICE_WAIT_TIMEOUT_S = 10.0
SERVICE_CALL_TIMEOUT_S = 15.0
IK_TIMEOUT_S = 2.0
PLANNING_TIMEOUT_S = 10.0


def joint_range_constraint(joint_name, minimum_rad, maximum_rad):
    if not math.isfinite(minimum_rad) or not math.isfinite(maximum_rad) or minimum_rad > maximum_rad:
        raise ValueError(f"Invalid planned range for {joint_name}.")
    midpoint = (minimum_rad + maximum_rad) / 2.0
    return JointConstraint(
        joint_name=joint_name, position=midpoint,
        tolerance_below=midpoint - minimum_rad, tolerance_above=maximum_rad - midpoint,
        weight=1.0,
    )


def pick_joint_constraints(a1_min_rad, a6_bounds_rad):
    constraints = []
    if a1_min_rad is not None:
        constraints.append(joint_range_constraint(
            JOINT_NAMES[0], a1_min_rad, math.radians(SAFE_JOINT_LIMITS_DEG[0][1]),
        ))
    if a6_bounds_rad is not None:
        constraints.append(joint_range_constraint(JOINT_NAMES[5], *a6_bounds_rad))
    return constraints


class MotionPlanningError(RuntimeError):
    """Retain the actual request/response without inventing a failure cause."""

    def __init__(self, context, request, result):
        self.request = request
        self.result = result
        code = result.error_code.val
        name = next(
            (key for key in dir(MoveItErrorCodes)
             if key.isupper() and getattr(MoveItErrorCodes, key) == code),
            "UNKNOWN",
        )
        super().__init__(
            f"{context} failed with MoveIt error code {code} ({name}); "
            f"planning_time={result.planning_time:.3f}s, "
            f"group={result.group_name!r}, "
            f"trajectory_points={len(result.trajectory.joint_trajectory.points)}. "
            "This code alone does not identify IK, collision or goal-sampling cause."
        )


def deg_to_rad(values: Sequence[float]) -> List[float]:
    return [math.radians(value) for value in values]


def rad_to_deg(values: Sequence[float]) -> List[float]:
    return [math.degrees(value) for value in values]


def validate_finite(values: Sequence[float], name: str) -> None:
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{name} contains invalid numeric values.")


def reorder_joints(
    names: Sequence[str],
    positions: Sequence[float],
) -> List[float]:
    if len(names) != len(positions):
        raise RuntimeError(
            "Joint name and position arrays have different lengths."
        )

    joint_map = dict(zip(names, positions))

    try:
        ordered = [float(joint_map[name]) for name in JOINT_NAMES]
    except KeyError as exc:
        raise RuntimeError(
            f"MoveIt response is missing {exc}."
        ) from exc

    validate_finite(ordered, "Joint solution")
    return ordered


def validate_cartesian_offset(
    dx: float,
    dy: float,
    dz: float,
) -> None:
    values = {"dx": dx, "dy": dy, "dz": dz}

    for name, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")

        if abs(value) > MAX_CARTESIAN_OFFSET_M:
            raise ValueError(
                f"{name}={value:.4f} m exceeds the "
                f"{MAX_CARTESIAN_OFFSET_M:.3f} m "
                "per-command Cartesian safety limit."
            )


def print_pose(title, pose_stamped) -> None:
    p = pose_stamped.pose.position
    q = pose_stamped.pose.orientation

    print(title)
    print(
        f"  Position: "
        f"X={p.x:.4f} m  "
        f"Y={p.y:.4f} m  "
        f"Z={p.z:.4f} m"
    )
    print(
        f"  Quaternion: "
        f"x={q.x:.6f}  "
        f"y={q.y:.6f}  "
        f"z={q.z:.6f}  "
        f"w={q.w:.6f}"
    )


class MoveItBridge(Node):
    def __init__(self):
        super().__init__("kuka_robot_motion")

        self.fk_client = self.create_client(
            GetPositionFK,
            "/compute_fk",
        )

        self.ik_client = self.create_client(
            GetPositionIK,
            "/compute_ik",
        )

        self.plan_client = self.create_client(
            GetMotionPlan,
            "/plan_kinematic_path",
        )

        self.state_validity_client = self.create_client(
            GetStateValidity,
            "/check_state_validity",
        )
        self.scene_client = self.create_client(GetPlanningScene, "/get_planning_scene")

    def get_world_object(self, object_id):
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        response = self._call(self.scene_client, request, "/get_planning_scene")
        for collision_object in response.scene.world.collision_objects:
            if collision_object.id == object_id:
                return collision_object
        raise RuntimeError(f"Required collision object '{object_id}' is missing.")

    def wait_for_services(self) -> None:
        services = [
            (self.fk_client, "/compute_fk"),
            (self.ik_client, "/compute_ik"),
            (self.plan_client, "/plan_kinematic_path"),
            (self.state_validity_client, "/check_state_validity"),
        ]

        print("Waiting for MoveIt services...")

        for client, name in services:
            if not client.wait_for_service(
                timeout_sec=SERVICE_WAIT_TIMEOUT_S
            ):
                raise RuntimeError(
                    f"{name} is not available. "
                    "Make sure MoveIt is running."
                )

        print("MoveIt services ready.")

    def _call(self, client, request, name):
        future = client.call_async(request)

        rclpy.spin_until_future_complete(
            self,
            future,
            timeout_sec=SERVICE_CALL_TIMEOUT_S,
        )

        if not future.done():
            future.cancel()
            raise TimeoutError(
                f"{name} did not respond within "
                f"{SERVICE_CALL_TIMEOUT_S:.1f} seconds."
            )

        response = future.result()

        if response is None:
            raise RuntimeError(f"{name} returned no response.")

        return response

    def compute_fk(
        self,
        joints_rad: Sequence[float],
        link_name=TCP_LINK,
        frame_id=BASE_FRAME,
    ):
        request = GetPositionFK.Request()

        request.header.frame_id = frame_id
        request.fk_link_names = [link_name]

        request.robot_state.joint_state.name = list(JOINT_NAMES)
        request.robot_state.joint_state.position = list(joints_rad)

        response = self._call(
            self.fk_client,
            request,
            "/compute_fk",
        )

        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(
                "FK failed with MoveIt error code "
                f"{response.error_code.val}."
            )

        if not response.pose_stamped:
            raise RuntimeError(
                "FK succeeded but returned no TCP pose."
            )

        return response.pose_stamped[0]

    def is_state_valid(
        self,
        joints_rad: Sequence[float],
    ) -> bool:
        if len(joints_rad) != len(JOINT_NAMES):
            raise ValueError(
                f"Expected {len(JOINT_NAMES)} joints, got {len(joints_rad)}."
            )

        validate_finite(joints_rad, "State-validity joint state")

        request = GetStateValidity.Request()
        request.group_name = PLANNING_GROUP
        request.robot_state.joint_state.name = list(JOINT_NAMES)
        request.robot_state.joint_state.position = list(joints_rad)

        response = self._call(
            self.state_validity_client,
            request,
            "/check_state_validity",
        )

        if not response.valid:
            print("    COLLISION CONTACTS:")
            if response.contacts:
                seen = set()
                for contact in response.contacts:
                    pair = (
                        contact.contact_body_1,
                        contact.contact_body_2,
                    )
                    if pair not in seen:
                        seen.add(pair)
                        print(
                            f"      {contact.contact_body_1}"
                            f"  <->  "
                            f"{contact.contact_body_2}"
                        )
            else:
                print("      collision reported, but no contacts returned")

        return bool(response.valid)

    def solve_ik(
        self,
        current_joints_rad: Sequence[float],
        target_pose,
        avoid_collisions: bool = True,
        a1_min_rad=None,
        a6_bounds_rad=None,
    ) -> List[float]:
        request = GetPositionIK.Request()

        request.ik_request.group_name = PLANNING_GROUP
        request.ik_request.ik_link_name = TCP_LINK
        request.ik_request.avoid_collisions = bool(avoid_collisions)
        request.ik_request.constraints.joint_constraints.extend(
            pick_joint_constraints(a1_min_rad, a6_bounds_rad)
        )

        request.ik_request.robot_state.joint_state.name = list(
            JOINT_NAMES
        )
        request.ik_request.robot_state.joint_state.position = list(
            current_joints_rad
        )

        request.ik_request.pose_stamped = target_pose

        whole_seconds = int(IK_TIMEOUT_S)
        request.ik_request.timeout.sec = whole_seconds
        request.ik_request.timeout.nanosec = int(
            (IK_TIMEOUT_S - whole_seconds) * 1e9
        )

        response = self._call(
            self.ik_client,
            request,
            "/compute_ik",
        )

        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(
                "IK failed with MoveIt error code "
                f"{response.error_code.val}."
            )

        return reorder_joints(
            response.solution.joint_state.name,
            response.solution.joint_state.position,
        )

    def plan(
        self,
        start_joints_rad: Sequence[float],
        goal_joints_rad: Sequence[float],
    ) -> Tuple[object, List[List[float]]]:
        request = GetMotionPlan.Request()
        motion_request = request.motion_plan_request

        motion_request.group_name = PLANNING_GROUP
        motion_request.num_planning_attempts = 10
        motion_request.allowed_planning_time = PLANNING_TIMEOUT_S

        motion_request.start_state.joint_state.name = list(JOINT_NAMES)
        motion_request.start_state.joint_state.position = list(
            start_joints_rad
        )

        goal_constraints = Constraints()

        for name, position in zip(
            JOINT_NAMES,
            goal_joints_rad,
        ):
            constraint = JointConstraint()
            constraint.joint_name = name
            constraint.position = float(position)
            constraint.tolerance_above = 0.001
            constraint.tolerance_below = 0.001
            constraint.weight = 1.0

            goal_constraints.joint_constraints.append(constraint)

        motion_request.goal_constraints = [goal_constraints]

        response = self._call(
            self.plan_client,
            request,
            "/plan_kinematic_path",
        )

        result = response.motion_plan_response

        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise MotionPlanningError("Planning", request, result)

        trajectory = result.trajectory.joint_trajectory

        if not trajectory.points:
            raise RuntimeError(
                "MoveIt returned an empty trajectory."
            )

        waypoints = []

        for point in trajectory.points:
            waypoint = reorder_joints(
                trajectory.joint_names,
                point.positions,
            )
            waypoints.append(waypoint)

        return result, waypoints

    def plan_to_pose(
        self,
        start_joints_rad: Sequence[float],
        target_pose,
        position_tolerance_m: float = 0.005,
        orientation_tolerance_rad: float = math.radians(2.0),
        allowed_planning_time_s: float = PLANNING_TIMEOUT_S,
        a1_min_rad=None,
        a6_bounds_rad=None,
    ) -> Tuple[object, List[List[float]]]:
        """
        Ask MoveIt to plan directly to a TCP pose goal.

        Unlike solve_ik() followed by plan(), this does NOT lock planning
        to one pre-selected IK solution. MoveIt may choose any valid joint
        configuration that satisfies the Cartesian goal constraints while
        respecting the planning scene and robot limits.
        """

        request = GetMotionPlan.Request()
        motion_request = request.motion_plan_request

        if (
            not math.isfinite(float(allowed_planning_time_s))
            or float(allowed_planning_time_s) <= 0.0
        ):
            raise ValueError("allowed_planning_time_s must be finite and positive.")

        motion_request.group_name = PLANNING_GROUP
        motion_request.num_planning_attempts = 10
        motion_request.allowed_planning_time = float(allowed_planning_time_s)

        motion_request.start_state.joint_state.name = list(JOINT_NAMES)
        motion_request.start_state.joint_state.position = list(
            start_joints_rad
        )
        motion_request.path_constraints.joint_constraints.extend(
            pick_joint_constraints(a1_min_rad, a6_bounds_rad)
        )

        goal_constraints = Constraints()

        # Position goal: TCP must lie within a small sphere around the
        # requested Cartesian target.
        position_constraint = PositionConstraint()
        position_constraint.header.frame_id = BASE_FRAME
        position_constraint.link_name = TCP_LINK
        position_constraint.weight = 1.0

        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [float(position_tolerance_m)]

        position_constraint.constraint_region.primitives.append(sphere)
        position_constraint.constraint_region.primitive_poses.append(
            target_pose.pose
        )

        goal_constraints.position_constraints.append(
            position_constraint
        )

        # Orientation goal: keep the TCP orientation close to the
        # requested surface-normal orientation.
        orientation_constraint = OrientationConstraint()
        orientation_constraint.header.frame_id = BASE_FRAME
        orientation_constraint.link_name = TCP_LINK
        orientation_constraint.orientation = target_pose.pose.orientation
        orientation_constraint.absolute_x_axis_tolerance = float(
            orientation_tolerance_rad
        )
        orientation_constraint.absolute_y_axis_tolerance = float(
            orientation_tolerance_rad
        )

        # The suction cup is rotationally symmetric about its local Z
        # approach axis. Roll around that axis has no task significance,
        # so let MoveIt choose it freely instead of testing discrete rolls.
        orientation_constraint.absolute_z_axis_tolerance = math.pi
        orientation_constraint.weight = 1.0

        goal_constraints.orientation_constraints.append(
            orientation_constraint
        )

        motion_request.goal_constraints = [goal_constraints]

        response = self._call(
            self.plan_client,
            request,
            "/plan_kinematic_path",
        )

        result = response.motion_plan_response

        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise MotionPlanningError("Pose planning", request, result)

        trajectory = result.trajectory.joint_trajectory

        if not trajectory.points:
            raise RuntimeError(
                "MoveIt returned an empty pose-goal trajectory."
            )

        waypoints = []

        for point in trajectory.points:
            waypoint = reorder_joints(
                trajectory.joint_names,
                point.positions,
            )
            waypoints.append(waypoint)

        return result, waypoints


def make_relative_target_pose(
    current_pose,
    dx: float,
    dy: float,
    dz: float,
):
    target = type(current_pose)()

    target.header.frame_id = BASE_FRAME

    target.pose.position.x = current_pose.pose.position.x + dx
    target.pose.position.y = current_pose.pose.position.y + dy
    target.pose.position.z = current_pose.pose.position.z + dz

    target.pose.orientation.x = current_pose.pose.orientation.x
    target.pose.orientation.y = current_pose.pose.orientation.y
    target.pose.orientation.z = current_pose.pose.orientation.z
    target.pose.orientation.w = current_pose.pose.orientation.w

    x = target.pose.position.x
    y = target.pose.position.y
    z = target.pose.position.z

    print()
    print("Validating Cartesian target safety...")

    if not is_target_safe(x, y, z, verbose=True):
        raise ValueError(
            "Unsafe Cartesian target rejected before IK/planning."
        )

    return target


def _closest_safe_equivalent(before_deg, raw_after_deg, axis_index):
    """
    Resolve +/-360 degree representation wraps before they reach
    RViz or the physical controller.

    We choose the equivalent representation closest to the previous
    real/planned waypoint, but only if it remains inside the buffered
    joint limits for that axis.
    """

    safe_lo, safe_hi = SAFE_JOINT_LIMITS_DEG[axis_index]

    candidates = []

    for turns in range(-2, 3):
        value = float(raw_after_deg) + 360.0 * turns

        if safe_lo <= value <= safe_hi:
            candidates.append(value)

    if not candidates:
        axis = axis_index + 1
        raise ValueError(
            "Planned trajectory safety check failed: "
            f"A{axis}={raw_after_deg:.3f} deg has no equivalent "
            f"representation inside safe range "
            f"[{safe_lo:.3f}, {safe_hi:.3f}] deg."
        )

    return min(candidates, key=lambda value: abs(value - before_deg))


def validate_planned_waypoints(
    start_deg: Sequence[float],
    waypoints_rad: Sequence[Sequence[float]],
    max_delta_deg: float,
) -> List[List[float]]:
    """
    Normalize and validate every MoveIt waypoint before it may be
    replayed in RViz or sent to the real KUKA.

    Important: the returned values are the canonical trajectory that
    downstream preview/execution must use. Do not go back to the raw
    MoveIt joint representation after this function.
    """

    raw_waypoints_deg = [
        rad_to_deg(point)
        for point in waypoints_rad
    ]

    previous = list(float(v) for v in start_deg)
    validate_joint_safety(previous, "Trajectory start state")

    normalized_waypoints = []

    for waypoint_number, raw_waypoint in enumerate(
        raw_waypoints_deg,
        start=1,
    ):
        validate_finite(
            raw_waypoint,
            f"Trajectory waypoint {waypoint_number}",
        )

        waypoint = []

        for axis_index, (before, raw_after) in enumerate(
            zip(previous, raw_waypoint)
        ):
            after = _closest_safe_equivalent(
                before,
                raw_after,
                axis_index,
            )
            waypoint.append(after)

        validate_joint_safety(
            waypoint,
            f"Trajectory waypoint {waypoint_number}",
        )

        for axis, (before, after) in enumerate(
            zip(previous, waypoint),
            start=1,
        ):
            delta = abs(after - before)

            if max_delta_deg > 0 and delta > max_delta_deg + 1e-6:
                raise ValueError(
                    "Planned trajectory command check failed: "
                    f"waypoint {waypoint_number}, A{axis} changes "
                    f"by {delta:.3f} deg. Maximum permitted change "
                    f"per driver command is {max_delta_deg:.3f} deg."
                )

        normalized_waypoints.append(waypoint)
        previous = waypoint

    if not normalized_waypoints:
        raise ValueError("MoveIt trajectory contains no validated waypoints.")

    return normalized_waypoints


def remove_collinear_waypoints(
    start_deg: Sequence[float],
    waypoints_deg: Sequence[Sequence[float]],
    path_tolerance_deg: float = 1e-4,
) -> List[List[float]]:
    """
    Remove only redundant samples that lie on the same ordered joint-space
    line segment.

    This is not geometric shortcutting: every removed point must lie within
    ``path_tolerance_deg`` (per axis) of the segment retained in its place,
    and the projection parameters must remain ordered.  The final waypoint is
    always retained.  Callers must still collision-check the returned path.
    """

    if path_tolerance_deg < 0:
        raise ValueError("path_tolerance_deg must be >= 0")

    start = [float(value) for value in start_deg]
    validate_finite(start, "Collinear-reduction start state")

    points = []
    for index, raw_point in enumerate(waypoints_deg, start=1):
        point = [float(value) for value in raw_point]
        if len(point) != len(start):
            raise ValueError(
                f"Waypoint {index} has {len(point)} axes; "
                f"expected {len(start)}."
            )
        validate_finite(point, f"Collinear-reduction waypoint {index}")
        points.append(point)

    if not points:
        raise ValueError("Cannot reduce an empty trajectory.")

    def follows_same_segment(anchor, intermediates, endpoint):
        direction = [after - before for before, after in zip(anchor, endpoint)]
        length_squared = sum(value * value for value in direction)

        if length_squared <= 1e-18:
            return all(
                max(abs(value - base) for value, base in zip(point, anchor))
                <= path_tolerance_deg
                for point in intermediates
            )

        previous_alpha = -1e-12
        for point in intermediates:
            offset = [value - base for value, base in zip(point, anchor)]
            alpha = sum(
                value * direction_value
                for value, direction_value in zip(offset, direction)
            ) / length_squared

            if alpha < previous_alpha or alpha < -1e-12 or alpha > 1.0 + 1e-12:
                return False

            projected = [
                base + alpha * direction_value
                for base, direction_value in zip(anchor, direction)
            ]
            if max(
                abs(value - projected_value)
                for value, projected_value in zip(point, projected)
            ) > path_tolerance_deg:
                return False

            previous_alpha = alpha

        return True

    retained = []
    anchor = start
    first = 0

    while first < len(points):
        farthest = first
        for candidate in range(first + 1, len(points)):
            if follows_same_segment(
                anchor,
                points[first:candidate],
                points[candidate],
            ):
                farthest = candidate
            else:
                break

        retained.append(list(points[farthest]))
        anchor = points[farthest]
        first = farthest + 1

    return retained


def densify_and_validate_collision_free(
    moveit: MoveItBridge,
    start_deg: Sequence[float],
    waypoints_deg: Sequence[Sequence[float]],
    max_joint_step_deg: float = 0.5,
    validate_sample=None,
) -> List[List[float]]:
    """
    Interpolate every physical joint-command segment so no joint changes
    by more than max_joint_step_deg between consecutive commands.

    Every generated state is checked with MoveIt's current planning scene.
    The returned dense trajectory is the canonical trajectory that should
    be previewed and physically executed.
    """

    if max_joint_step_deg <= 0:
        raise ValueError("max_joint_step_deg must be > 0")

    previous = [float(v) for v in start_deg]
    validate_joint_safety(previous, "Dense trajectory start state")

    if not moveit.is_state_valid(deg_to_rad(previous)):
        raise RuntimeError(
            "Dense trajectory start state is in collision."
        )

    dense = []

    for segment_index, raw_target in enumerate(waypoints_deg, start=1):
        target = [float(v) for v in raw_target]

        validate_joint_safety(
            target,
            f"Dense trajectory segment {segment_index} target",
        )

        largest_delta = max(
            abs(after - before)
            for before, after in zip(previous, target)
        )

        steps = max(
            1,
            int(math.ceil(largest_delta / max_joint_step_deg)),
        )

        for step in range(1, steps + 1):
            alpha = step / steps

            state = [
                before + alpha * (after - before)
                for before, after in zip(previous, target)
            ]

            validate_joint_safety(
                state,
                (
                    f"Dense trajectory segment {segment_index}, "
                    f"sample {step}/{steps}"
                ),
            )

            if not moveit.is_state_valid(deg_to_rad(state)):
                raise RuntimeError(
                    "Dense collision validation failed at "
                    f"segment {segment_index}, sample {step}/{steps}."
                )

            if validate_sample is not None:
                validate_sample(state)
            dense.append(state)

        previous = target

    if not dense:
        raise ValueError("Dense trajectory contains no waypoints.")

    return dense


def execute_waypoints(
    kuka: KukaClient,
    waypoints_deg: Sequence[Sequence[float]],
) -> List[float]:
    total = len(waypoints_deg)

    print()
    print(f"Executing {total} planned waypoint(s)...")

    actual = kuka.get_joints()

    for index, target in enumerate(
        waypoints_deg,
        start=1,
    ):
        # Defense in depth immediately before each hardware command.
        validate_joint_safety(
            target,
            f"Physical waypoint {index}/{total}",
        )

        print(
            f"  Waypoint {index}/{total}: "
            + format_joints(target)
        )

        actual = kuka.move_joints(target)

    return actual


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Relative Cartesian motion for the physical "
            "KUKA KR6 using MoveIt planning."
        )
    )

    parser.add_argument("--dx", type=float, default=0.0)
    parser.add_argument("--dy", type=float, default=0.0)
    parser.add_argument("--dz", type=float, default=0.0)
    parser.add_argument(
        "--execute",
        action="store_true",
        help=(
            "Physically execute the planned motion. "
            "Without this flag the program is dry-run only."
        ),
    )

    args = parser.parse_args()

    try:
        validate_cartesian_offset(args.dx, args.dy, args.dz)

        if (
            abs(args.dx) < 1e-9
            and abs(args.dy) < 1e-9
            and abs(args.dz) < 1e-9
        ):
            raise ValueError("Requested Cartesian motion is zero.")

    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    rclpy.init()
    moveit = MoveItBridge()

    try:
        moveit.wait_for_services()

        kuka_config = KukaConfig(
            joint_limits_deg=SAFE_JOINT_LIMITS_DEG,
        )

        with KukaClient(kuka_config) as kuka:
            print()
            print("Reading physical KUKA state...")

            current_deg = kuka.get_joints()
            current_rad = deg_to_rad(current_deg)

            print("Physical joints:")
            print("  " + format_joints(current_deg))

            print()
            print("Computing FK from physical joints...")

            current_pose = moveit.compute_fk(current_rad)
            print_pose("Current TCP:", current_pose)

            target_pose = make_relative_target_pose(
                current_pose,
                args.dx,
                args.dy,
                args.dz,
            )

            print()
            print("Requested Cartesian translation:")
            print(
                f"  dX={args.dx:+.4f} m  "
                f"dY={args.dy:+.4f} m  "
                f"dZ={args.dz:+.4f} m"
            )

            print()
            print_pose("Target TCP:", target_pose)

            print()
            print("Solving IK...")

            ik_rad = moveit.solve_ik(current_rad, target_pose)
            print("IK SUCCESS")
            print("  " + format_joints(rad_to_deg(ik_rad)))

            print()
            print("Planning trajectory...")

            _, waypoints_rad = moveit.plan(current_rad, ik_rad)

            waypoints_deg = validate_planned_waypoints(
                current_deg,
                waypoints_rad,
                kuka_config.max_single_command_delta_deg,
            )

            final_deg = waypoints_deg[-1]

            print("PLANNING + SAFETY SUCCESS")
            print(f"  Planned waypoints: {len(waypoints_deg)}")
            print("  Final: " + format_joints(final_deg))

            if not args.execute:
                print()
                print("DRY RUN COMPLETE - no physical motion commanded.")
                return 0

            actual_deg = execute_waypoints(kuka, waypoints_deg)

            print()
            print("Physical motion complete.")
            print("Actual joints:")
            print("  " + format_joints(actual_deg))

        return 0

    except (
        ValueError,
        RuntimeError,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        print()
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    except KeyboardInterrupt:
        print()
        print("Interrupted by user.")
        return 130

    finally:
        moveit.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
