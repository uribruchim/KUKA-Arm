#!/usr/bin/env python3

import math


# ============================================================
# TARGET / WORKSPACE SAFETY
# ============================================================

# Measured inner bin corners
C1 = (-0.692138, -0.248109)
C2 = (-0.686330, -0.511516)
C3 = (-0.308199, -0.503178)
C4 = (-0.314007, -0.239771)

CORNERS = [C1, C2, C3, C4]

# Vertical limits
# Z_BOTTOM is specifically the measured BIN floor.
Z_BOTTOM = (-0.027175 - 0.028892 - 0.029660 - 0.033299) / 4.0
Z_TOP = 0.106546

# Lowest allowed TCP target outside the bin.
# The visible tabletop is currently around Z=-0.05 m, so this preserves
# a conservative lower hard-stop beneath the usable table surface.
OUTSIDE_BIN_Z_MIN = -0.080

# Keep low targets away from bin walls
XY_MARGIN = 0.020

# Kept only as a documented approach-height reference.
# Free space above the rim is ultimately constrained by the
# MoveIt collision environment, not by an artificial Z cap.
Z_ABOVE_RIM = 0.100


# ============================================================
# KUKA KR6 R900-2 JOINT SAFETY
# ============================================================

# Verified URDF/software position limits, degrees.
# Verified directly from the physical KR C4 controller:
# $SOFTN_END / $SOFTP_END, 2026-09-03.
JOINT_LIMITS_DEG = (
    (-170.0, 170.0),   # A1
    (-130.0, 45.0),    # A2
    (   0.0, 160.0),   # A3
    (-185.0, 185.0),   # A4
    ( -60.0, 98.0),    # A5
    (-275.0, 315.0),   # A6
)

# Never intentionally command the controller right up to a
# software-limit boundary. This buffer is applied on both sides.
JOINT_LIMIT_BUFFER_DEG = 0.25

# Equivalent +/-360 degree representations are normalized in
# robot_motion.validate_planned_waypoints() before preview/execution.
# We intentionally do NOT impose an arbitrary per-waypoint angle cap:
# MoveIt may return sparse but valid collision-checked joint paths.


def get_safe_joint_limits_deg():
    return tuple(
        (
            float(lo) + JOINT_LIMIT_BUFFER_DEG,
            float(hi) - JOINT_LIMIT_BUFFER_DEG,
        )
        for lo, hi in JOINT_LIMITS_DEG
    )


SAFE_JOINT_LIMITS_DEG = get_safe_joint_limits_deg()


def validate_safety_configuration():
    if len(JOINT_LIMITS_DEG) != 6:
        raise ValueError("JOINT_LIMITS_DEG must contain exactly six axes.")

    if not math.isfinite(JOINT_LIMIT_BUFFER_DEG) or JOINT_LIMIT_BUFFER_DEG <= 0:
        raise ValueError("JOINT_LIMIT_BUFFER_DEG must be a positive finite value.")

    for axis, ((lo, hi), (safe_lo, safe_hi)) in enumerate(
        zip(JOINT_LIMITS_DEG, SAFE_JOINT_LIMITS_DEG),
        start=1,
    ):
        if not all(math.isfinite(v) for v in (lo, hi, safe_lo, safe_hi)):
            raise ValueError(f"A{axis} joint limits contain non-finite values.")

        if lo >= hi:
            raise ValueError(f"A{axis} joint limits are invalid: {lo} >= {hi}.")

        if safe_lo >= safe_hi:
            raise ValueError(
                f"A{axis} safety buffer leaves no valid joint range."
            )

    return True


def validate_joint_safety(joints_deg, context="Joint target"):
    if len(joints_deg) != 6:
        raise ValueError(
            f"{context}: expected 6 joint values, got {len(joints_deg)}."
        )

    for axis, (value, safe_limit) in enumerate(
        zip(joints_deg, SAFE_JOINT_LIMITS_DEG),
        start=1,
    ):
        value = float(value)
        safe_lo, safe_hi = safe_limit
        lo, hi = JOINT_LIMITS_DEG[axis - 1]

        if not math.isfinite(value):
            raise ValueError(
                f"{context}: A{axis} contains invalid value {value}."
            )

        if not (safe_lo <= value <= safe_hi):
            raise ValueError(
                f"{context}: A{axis}={value:.3f} deg is outside "
                f"safe range [{safe_lo:.3f}, {safe_hi:.3f}] deg "
                f"(robot/model limits [{lo:.3f}, {hi:.3f}] deg, "
                f"buffer {JOINT_LIMIT_BUFFER_DEG:.1f} deg)."
            )

    return True


PICK_POLE_CLEARANCE_M = 0.080  # 50 mm from cup to object edge, plus 30 mm.
PICK_A6_MAX_DELTA_DEG = 179.0  # Keep wrist travel and individual commands below a half-turn.


def pick_a6_bounds_deg(home_a6_deg):
    safe_lower, safe_upper = SAFE_JOINT_LIMITS_DEG[5]
    return (
        max(safe_lower, home_a6_deg - PICK_A6_MAX_DELTA_DEG),
        min(safe_upper, home_a6_deg + PICK_A6_MAX_DELTA_DEG),
    )


def validate_pick_a6(home_a6_deg, previous_a6_deg, waypoints_deg):
    lower, upper = pick_a6_bounds_deg(home_a6_deg)
    for index, joints in enumerate(waypoints_deg, start=1):
        angle = joints[5]
        if not lower - 1e-6 <= angle <= upper + 1e-6:
            raise ValueError(f"Pick path leaves the HOME wrist range at waypoint {index}: A6={angle:.3f}°.")
        if abs(angle - previous_a6_deg) > PICK_A6_MAX_DELTA_DEG + 1e-6:
            raise ValueError(f"Pick path requests a large A6 step at waypoint {index}.")
        previous_a6_deg = angle


def validate_pick_a1(a1_floor_deg, waypoints_deg):
    for index, joints in enumerate(waypoints_deg, start=1):
        if joints[0] < a1_floor_deg - 1e-6:
            raise ValueError(
                f"Pick path crosses left of HOME at waypoint {index}: "
                f"A1={joints[0]:.3f}° below {a1_floor_deg:.3f}°."
            )


# ============================================================
# TARGET GEOMETRY HELPERS
# ============================================================

def point_in_polygon(x, y, polygon):
    inside = False
    j = len(polygon) - 1

    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        intersects = (
            ((yi > y) != (yj > y))
            and
            (
                x
                <
                (xj - xi) * (y - yi) / (yj - yi + 1e-12)
                + xi
            )
        )

        if intersects:
            inside = not inside

        j = i

    return inside


def distance_to_segment(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay

    length_sq = dx * dx + dy * dy

    if length_sq == 0.0:
        return math.hypot(px - ax, py - ay)

    t = (
        (px - ax) * dx
        + (py - ay) * dy
    ) / length_sq

    t = max(0.0, min(1.0, t))

    cx = ax + t * dx
    cy = ay + t * dy

    return math.hypot(px - cx, py - cy)


def is_target_safe(x, y, z, verbose=False):
    if not all(math.isfinite(v) for v in (x, y, z)):
        if verbose:
            print("REJECTED: target contains invalid numeric values.")
        return False

    inside_bin = point_in_polygon(x, y, CORNERS)

    # The bin floor limit applies only to targets geometrically inside
    # the bin. The surrounding tabletop is physically lower.
    if inside_bin and z < Z_BOTTOM:
        if verbose:
            print("REJECTED: target is below bin floor.")
        return False

    # Outside the bin, keep a separate hard lower workspace boundary.
    if not inside_bin and z < OUTSIDE_BIN_Z_MIN:
        if verbose:
            print("REJECTED: outside-bin target is below workspace floor.")
        return False

    # --------------------------------------------------------
    # LOW WORKSPACE
    # --------------------------------------------------------
    if z <= Z_TOP:
        # If the target is inside the bin, preserve the existing
        # conservative clearance from the bin walls.
        if inside_bin:
            min_wall_distance = float("inf")

            for i in range(4):
                ax, ay = CORNERS[i]
                bx, by = CORNERS[(i + 1) % 4]

                d = distance_to_segment(
                    x,
                    y,
                    ax,
                    ay,
                    bx,
                    by,
                )

                min_wall_distance = min(min_wall_distance, d)

            if min_wall_distance < XY_MARGIN:
                if verbose:
                    print("REJECTED: target is too close to bin wall.")
                    print(f"Distance = {min_wall_distance:.3f} m")
                return False

            if verbose:
                print("TARGET SAFE - INSIDE BIN")
                print(
                    f"Minimum wall distance: "
                    f"{min_wall_distance:.3f} m"
                )

            return True

        # Low targets outside the bin are required for disposal,
        # retreat, and camera-clearance motions. They are no longer
        # rejected merely for being outside the bin. The measured
        # floor limit above still applies, and the complete trajectory
        # remains subject to MoveIt collision checking and joint limits.
        if verbose:
            print("TARGET SAFE - LOW TARGET OUTSIDE BIN")
            print(
                "Target will be checked against the full "
                "MoveIt collision environment."
            )

        return True

    # --------------------------------------------------------
    # FREE SPACE ABOVE THE BIN
    # --------------------------------------------------------
    if verbose:
        print("TARGET SAFE - ABOVE BIN")
        print(
            "Free-space target will be checked against "
            "the full MoveIt collision environment."
        )

    return True


if __name__ == "__main__":
    validate_safety_configuration()

    print("Safety limits configuration valid.")
    print(f"XY margin: {XY_MARGIN:.3f} m")
    print(f"Joint buffer: {JOINT_LIMIT_BUFFER_DEG:.1f} deg")
    print("Safe joint ranges:")

    for axis, (lo, hi) in enumerate(SAFE_JOINT_LIMITS_DEG, start=1):
        print(f"  A{axis}: [{lo:.1f}, {hi:.1f}] deg")
