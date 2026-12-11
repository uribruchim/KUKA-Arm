#!/usr/bin/env python3
"""Execute one explicitly authorized, previously previewed VLM trajectory."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from click_to_move import HOME_JOINTS_DEG, PHYSICAL_START_STATE_TOLERANCE_DEG
from kuka_client import KukaClient, KukaConfig
from robot_motion import execute_waypoints
from safety_limits import (
    PICK_A6_MAX_DELTA_DEG, PICK_POLE_CLEARANCE_M, SAFE_JOINT_LIMITS_DEG,
    validate_joint_safety, validate_pick_a1, validate_pick_a6,
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    authorization = json.loads(args.authorization.read_text(encoding="utf-8"))
    if plan.get("schema") not in {
        "kuka_vlm_frozen_plan_v1", "kuka_vlm_frozen_plan_v2"
    }:
        raise RuntimeError("Unsupported frozen plan")
    if plan["schema"] == "kuka_vlm_frozen_plan_v1" and plan.get("source") != "recovery":
        raise RuntimeError("Replan in RViz with the current right-side and pole clearance rules.")
    if authorization.get("decision") != "execute_physical_once":
        raise RuntimeError("Physical authorization is missing")
    if authorization.get("plan_sha256") != sha256(args.plan):
        raise RuntimeError("Authorization does not match this frozen plan")
    issued = datetime.fromisoformat(authorization["issued_utc"])
    age = (datetime.now(timezone.utc) - issued).total_seconds()
    if not 0 <= age <= 300:
        raise RuntimeError("Physical authorization expired; review and approve again")

    current = [float(v) for v in plan["current_deg"]]
    waypoints = [[float(v) for v in point] for point in plan["waypoints_deg"]]
    if plan.get("schema") == "kuka_vlm_frozen_plan_v2":
        phases = plan.get("phases_deg")
        names = ("transit_outbound", "axial_insert", "axial_retract", "transit_return")
        if plan.get("motion_mode") != "axial_contact" or not isinstance(phases, dict):
            raise RuntimeError("Invalid frozen contact plan")
        derived = [[float(v) for v in point] for name in names for point in phases.get(name, [])]
        if derived != waypoints:
            raise RuntimeError("Frozen contact phases do not match the waypoint list")
        validation = plan.get("contact_validation", {})
        spec = validation.get("spec", {}) if isinstance(validation, dict) else {}
        if spec.get("physical_contact_enabled") is not True:
            raise RuntimeError(
                "Physical contact is locked until calibration and compression limits are verified"
            )
        if str(spec.get("calibration_revision", "")) in {"", "UNVERIFIED"}:
            raise RuntimeError("Physical contact calibration is not verified")
        requested = float(spec["requested_compression_m"])
        verified = float(spec["verified_physical_compression_limit_m"])
        if requested < 0.0 or requested > verified:
            raise RuntimeError("Contact compression exceeds the verified physical limit")
        insertion = phases["axial_insert"]
        expected_retract = list(reversed([phases["transit_outbound"][-1]] + insertion[:-1]))
        if phases["axial_retract"] != expected_retract:
            raise RuntimeError("Axial retract is not the exact reverse contact path")
    if len(current) != 6 or not waypoints or any(len(point) != 6 for point in waypoints):
        raise RuntimeError("Frozen plan has invalid joint dimensions")
    if any(not math.isfinite(v) for point in [current] + waypoints for v in point):
        raise RuntimeError("Frozen plan contains non-finite joint values")
    validate_joint_safety(current, "Frozen plan start")
    for index, point in enumerate(waypoints, 1):
        validate_joint_safety(point, f"Frozen physical waypoint {index}/{len(waypoints)}")
    if plan["schema"] == "kuka_vlm_frozen_plan_v2":
        route_validation = plan.get("route_validation", {})
        if (
            route_validation.get("pole_separation_m") != PICK_POLE_CLEARANCE_M
            or route_validation.get("a6_max_delta_deg") != PICK_A6_MAX_DELTA_DEG
            or route_validation.get("a1_floor_deg") != current[0]
            or not math.isfinite(route_validation.get("tcp_max_x_m", math.nan))
        ):
            raise RuntimeError("Replan in RViz with the current right-side and pole clearance rules.")
        validate_pick_a1(current[0], waypoints)
        validate_pick_a6(current[5], current[5], waypoints)

    consuming = args.authorization.with_suffix(".consuming")
    args.authorization.replace(consuming)
    config = KukaConfig(joint_limits_deg=SAFE_JOINT_LIMITS_DEG)
    result = {"status": "failed", "plan_sha256": sha256(args.plan)}
    try:
        with KukaClient(config) as kuka:
            actual = kuka.get_joints()
            differences = [abs(a - b) for a, b in zip(actual, current)]
            if max(differences) > PHYSICAL_START_STATE_TOLERANCE_DEG:
                raise RuntimeError(
                    "Robot moved after preview; frozen plan is stale. "
                    f"Maximum start error: {max(differences):.3f} deg"
                )
            if plan["schema"] == "kuka_vlm_frozen_plan_v2":
                validate_pick_a6(current[5], actual[5], waypoints)
            actual = execute_waypoints(kuka, waypoints)
            home_error = max(abs(a - b) for a, b in zip(actual, HOME_JOINTS_DEG))
            if home_error > 0.5:
                raise RuntimeError(
                    f"Physical sequence ended away from HOME ({home_error:.3f} deg)"
                )
            result.update({
                "status": "complete",
                "final_joints_deg": actual,
                "max_home_error_deg": home_error,
            })
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        args.result.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
