#!/usr/bin/env python3
"""Validated VLM-only axial contact motion built after a safe standoff plan."""

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np

from robot_motion import (
    deg_to_rad,
    densify_and_validate_collision_free,
    validate_planned_waypoints,
)
from safety_limits import pick_a6_bounds_deg, validate_pick_a1, validate_pick_a6


@dataclass(frozen=True)
class AxialContactSpec:
    standoff_m: float = 0.020
    requested_compression_m: float = 0.020
    preview_compression_limit_m: float = 0.020
    verified_physical_compression_limit_m: float = 0.0
    cartesian_step_m: float = 0.002
    dense_joint_step_deg: float = 0.25
    max_lateral_deviation_m: float = 0.0015
    max_axis_error_deg: float = 3.0
    calibration_revision: str = "UNVERIFIED"
    physical_contact_enabled: bool = False

    def validate(self):
        numeric = asdict(self)
        for key, value in numeric.items():
            if isinstance(value, (float, int)) and not math.isfinite(float(value)):
                raise ValueError(f"Contact setting {key} must be finite")
        if self.standoff_m <= 0.0:
            raise ValueError("Contact standoff must be positive")
        if not 0.0 <= self.requested_compression_m <= self.preview_compression_limit_m:
            raise ValueError("Requested compression exceeds the preview limit")
        if self.cartesian_step_m <= 0.0 or self.cartesian_step_m > 0.005:
            raise ValueError("Cartesian contact sample step must be in (0, 5] mm")
        if self.dense_joint_step_deg <= 0.0 or self.dense_joint_step_deg > 0.5:
            raise ValueError("Dense contact joint step must be in (0, 0.5] deg")
        if self.max_lateral_deviation_m <= 0.0:
            raise ValueError("Contact lateral-deviation bound must be positive")
        if self.max_axis_error_deg <= 0.0:
            raise ValueError("Contact axis-error bound must be positive")
        if self.physical_contact_enabled:
            if self.calibration_revision in {"", "UNVERIFIED"}:
                raise ValueError("Physical contact requires a verified calibration revision")
            if self.requested_compression_m > self.verified_physical_compression_limit_m:
                raise ValueError("Requested compression exceeds the verified physical limit")

    def to_dict(self):
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class AxialContactResult:
    insertion_waypoints_deg: list
    retract_waypoints_deg: list
    dense_state_count: int
    max_lateral_deviation_m: float
    max_axis_error_deg: float
    final_axial_travel_m: float
    spec: AxialContactSpec


def load_contact_spec(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "kuka_vlm_contact_config_v1":
        raise ValueError("Unsupported contact configuration schema")
    spec = AxialContactSpec(**payload["contact"])
    spec.validate()
    return spec


def _unit(vector, label):
    value = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(value))
    if value.shape != (3,) or not math.isfinite(norm) or norm < 1e-9:
        raise ValueError(f"{label} must be a finite non-zero 3-vector")
    return value / norm


def _quat_matrix(quaternion):
    x, y, z, w = [
        float(quaternion.x), float(quaternion.y),
        float(quaternion.z), float(quaternion.w),
    ]
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("Contact orientation quaternion is invalid")
    x, y, z, w = x/norm, y/norm, z/norm, w/norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def _position(pose_stamped):
    p = pose_stamped.pose.position
    return np.array([float(p.x), float(p.y), float(p.z)], dtype=float)


def _pose_at(template, position):
    pose = deepcopy(template)
    pose.pose.position.x = float(position[0])
    pose.pose.position.y = float(position[1])
    pose.pose.position.z = float(position[2])
    return pose


def _axis_error_deg(pose_stamped, desired_axis):
    actual = _quat_matrix(pose_stamped.pose.orientation) @ np.array([0.0, 0.0, 1.0])
    actual = _unit(actual, "TCP contact axis")
    dot = float(np.clip(np.dot(actual, desired_axis), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def build_validated_axial_contact_segment(
    moveit,
    start_deg,
    target_pose,
    surface_point_base,
    outward_normal_base,
    max_driver_delta_deg,
    spec,
    a1_floor_deg=None,
    home_a6_deg=None,
    validate_tcp=None,
):
    """Build a sampled approach/contact/retract segment and prove its FK envelope."""
    spec.validate()
    surface = np.asarray(surface_point_base, dtype=float)
    if surface.shape != (3,) or not np.all(np.isfinite(surface)):
        raise ValueError("Surface point must be a finite 3-vector")
    outward = _unit(outward_normal_base, "Surface normal")
    inward = -outward
    desired_tool_axis = inward
    exact_precontact = surface + spec.standoff_m * outward

    # First refine the tolerant MoveIt endpoint to the exact pre-contact pose.
    requested_positions = [exact_precontact]
    total_travel = spec.standoff_m + spec.requested_compression_m
    count = max(1, int(math.ceil(total_travel / spec.cartesian_step_m)))
    for index in range(1, count + 1):
        travel = total_travel * index / count
        requested_positions.append(exact_precontact + travel * inward)

    previous_deg = [float(value) for value in start_deg]
    ik_waypoints_deg = []
    constraints = {}
    if a1_floor_deg is not None:
        constraints["a1_min_rad"] = math.radians(a1_floor_deg)
    if home_a6_deg is not None:
        constraints["a6_bounds_rad"] = deg_to_rad(pick_a6_bounds_deg(home_a6_deg))
    for index, position in enumerate(requested_positions):
        pose = _pose_at(target_pose, position)
        solution_rad = moveit.solve_ik(
            deg_to_rad(previous_deg), pose, avoid_collisions=True, **constraints,
        )
        normalized = validate_planned_waypoints(
            previous_deg, [solution_rad], max_driver_delta_deg
        )[0]
        ik_waypoints_deg.append(normalized)
        previous_deg = normalized
    if a1_floor_deg is not None:
        validate_pick_a1(a1_floor_deg, ik_waypoints_deg)
    if home_a6_deg is not None:
        validate_pick_a6(home_a6_deg, start_deg[5], ik_waypoints_deg)

    # The tolerant OMPL endpoint may need a small correction while still in
    # free air. Validate it for collision separately; axial/lateral contact
    # bounds begin only at the exact pre-contact pose.
    dense_refinement = densify_and_validate_collision_free(
        moveit,
        start_deg,
        ik_waypoints_deg[:1],
        max_joint_step_deg=spec.dense_joint_step_deg,
    )
    precontact_fk = moveit.compute_fk(deg_to_rad(ik_waypoints_deg[0]))
    if validate_tcp is not None:
        for joints in dense_refinement:
            validate_tcp(moveit.compute_fk(deg_to_rad(joints)))
    precontact_error = float(np.linalg.norm(_position(precontact_fk) - exact_precontact))
    if precontact_error > 0.0015:
        raise RuntimeError(
            f"Exact pre-contact IK error is {precontact_error*1000:.2f} mm"
        )

    # Retain dense states as physical contact commands: the rods may only be
    # loaded on the verified axial envelope, not merely at sparse endpoints.
    dense_axial = densify_and_validate_collision_free(
        moveit,
        ik_waypoints_deg[0],
        ik_waypoints_deg[1:],
        max_joint_step_deg=spec.dense_joint_step_deg,
    )

    max_lateral = 0.0
    max_axis_error = 0.0
    previous_axial = -float("inf")
    final_axial = 0.0
    for index, joints_deg in enumerate(dense_axial, start=1):
        pose = moveit.compute_fk(deg_to_rad(joints_deg))
        if validate_tcp is not None:
            validate_tcp(pose)
        delta = _position(pose) - exact_precontact
        axial = float(np.dot(delta, inward))
        lateral = float(np.linalg.norm(delta - axial * inward))
        axis_error = _axis_error_deg(pose, desired_tool_axis)
        if axial + 0.0005 < previous_axial:
            raise RuntimeError(
                f"Contact insertion reverses axial direction at sample {index}"
            )
        if lateral > spec.max_lateral_deviation_m:
            raise RuntimeError(
                "Contact path lateral deviation is "
                f"{lateral*1000:.2f} mm at sample {index}; maximum is "
                f"{spec.max_lateral_deviation_m*1000:.2f} mm"
            )
        if axis_error > spec.max_axis_error_deg:
            raise RuntimeError(
                f"Contact tool-axis error is {axis_error:.2f} deg at sample {index}; "
                f"maximum is {spec.max_axis_error_deg:.2f} deg"
            )
        previous_axial = max(previous_axial, axial)
        final_axial = axial
        max_lateral = max(max_lateral, lateral)
        max_axis_error = max(max_axis_error, axis_error)

    endpoint_error = abs(final_axial - total_travel)
    if endpoint_error > 0.0015:
        raise RuntimeError(
            f"Contact endpoint axial error is {endpoint_error*1000:.2f} mm"
        )

    # Current state is not repeated in insertion. Reverse commands return to
    # that exact state, preserving the already-validated transit endpoint.
    # Free-air refinement samples prove collision clearance but need not become
    # hundreds of stop commands. Contact samples remain dense and canonical.
    insertion = [list(ik_waypoints_deg[0])] + [list(point) for point in dense_axial]
    retract = list(reversed([[float(v) for v in start_deg]] + insertion[:-1]))
    return AxialContactResult(
        insertion_waypoints_deg=insertion,
        retract_waypoints_deg=retract,
        dense_state_count=len(dense_refinement) + len(dense_axial),
        max_lateral_deviation_m=max_lateral,
        max_axis_error_deg=max_axis_error,
        final_axial_travel_m=final_axial,
        spec=spec,
    )
