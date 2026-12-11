#!/usr/bin/env python3

import math
import os
import rclpy
from std_msgs.msg import ColorRGBA

from rclpy.node import Node
from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.msg import ObjectColor, CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene


# ============================================================
# BIN - MEASURED INNER CORNERS
# ============================================================

C1 = (-0.692138, -0.248109)
C2 = (-0.686330, -0.511516)
C3 = (-0.308199, -0.503178)
C4 = (-0.314007, -0.239771)

CORNERS = [C1, C2, C3, C4]

Z_BIN_BOTTOM = (
    -0.027175
    -0.028892
    -0.029660
    -0.033299
) / 4.0

Z_BIN_TOP = 0.106546

BIN_WALL_THICKNESS = 0.025
BIN_WALL_EXTRA_HEIGHT = 0.080
BIN_FLOOR_THICKNESS = 0.020


# ============================================================
# FLOOR + CEILING
# ============================================================

# Top surface of the physical table outside the bin.
#
# RealSense measurements place the tabletop around Z=-0.05 m.
# The bin inner floor is around Z=-0.03 m and its modeled 20 mm
# thickness also places its underside around Z=-0.05 m.
#
# Model the outside tabletop slightly ABOVE the measured surface
# for conservative collision clearance.
Z_ROOM_FLOOR = -0.045

ROOM_FLOOR_THICKNESS = 0.050

# Lowest camera / overhead obstruction
Z_CEILING = 1.043132
CEILING_THICKNESS = 0.050

# Large floor/ceiling area
WORLD_X = 2.5
WORLD_Y = 2.5


# ============================================================
# POLE
# ============================================================

# Pole side parallel to bin C1-C2
POLE_SIDE_12 = (
    0.243840,
    -0.555169
)

# Pole side parallel to bin C1-C4
POLE_SIDE_14 = (
    0.285768,
    -0.510603
)

# Safety envelope:
# 0.5 cm toward workspace
# 2.5 cm away from workspace
POLE_TOWARD = 0.005
POLE_AWAY = 0.025


# ============================================================
# PHYSICAL PARTIAL WALL
# ============================================================

WALL_EDGE = (
    0.288661,
    0.332979
)

WALL_INNER_1 = (
    0.243521,
    0.523231
)

WALL_INNER_2 = (
    0.256338,
    0.549599
)

WALL_TOWARD = 0.005
WALL_AWAY = 0.025

# Extend well into forbidden side
PHYSICAL_WALL_LENGTH = 1.50


# ============================================================
# VIRTUAL SAFETY WALLS
# ============================================================

# Distance between bin edge and near face of virtual wall
SAFETY_GAP = 0.050
# Place the near face 10 cm beyond the modeled outer bin face.
FAR_EDGE_SAFETY_GAP = BIN_WALL_THICKNESS + 0.100

SAFETY_WALL_THICKNESS = 0.020

# IMPORTANT:
# add ONE METER beyond each end of the relevant bin edge
SAFETY_END_MARGIN = 1.000


# Third/new wall:
# parallel to C1-C4 on positive-Y side.
# Measured inner/near face.
NEW_WALL_POINT = (
    -0.083500,
    0.750496
)


# ============================================================
# HELPERS
# ============================================================

def make_box(object_id, x, y, z, sx, sy, sz, yaw=0.0):

    obj = CollisionObject()
    obj.header.frame_id = "base_link"
    obj.id = object_id

    primitive = SolidPrimitive()
    primitive.type = SolidPrimitive.BOX
    primitive.dimensions = [
        sx,
        sy,
        sz
    ]

    pose = Pose()

    pose.position.x = x
    pose.position.y = y
    pose.position.z = z

    pose.orientation.x = 0.0
    pose.orientation.y = 0.0
    pose.orientation.z = math.sin(yaw / 2.0)
    pose.orientation.w = math.cos(yaw / 2.0)

    obj.primitives.append(primitive)
    obj.primitive_poses.append(pose)

    obj.operation = CollisionObject.ADD

    return obj


def polygon_area(points):

    area = 0.0

    for i in range(len(points)):

        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]

        area += x1 * y2 - x2 * y1

    return area / 2.0


def rotate_local_to_world(cx, cy, lx, ly, yaw):

    x = (
        cx
        + lx * math.cos(yaw)
        - ly * math.sin(yaw)
    )

    y = (
        cy
        + lx * math.sin(yaw)
        + ly * math.cos(yaw)
    )

    return x, y


def world_to_local(x, y, cx, cy, yaw):

    dx = x - cx
    dy = y - cy

    lx = (
        dx * math.cos(yaw)
        + dy * math.sin(yaw)
    )

    ly = (
        -dx * math.sin(yaw)
        + dy * math.cos(yaw)
    )

    return lx, ly


def make_virtual_wall(
    name,
    p1,
    p2,
    outward_x,
    outward_y,
    gap=SAFETY_GAP,
):

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    edge_length = math.hypot(dx, dy)

    wall_length = (
        edge_length
        + 2.0 * SAFETY_END_MARGIN
    )

    yaw = math.atan2(dy, dx)

    # Measure the gap from the inner edge to the near face.
    offset = (
        gap
        + SAFETY_WALL_THICKNESS / 2.0
    )

    cx = (
        (p1[0] + p2[0]) / 2.0
        + outward_x * offset
    )

    cy = (
        (p1[1] + p2[1]) / 2.0
        + outward_y * offset
    )

    height = Z_CEILING - Z_ROOM_FLOOR

    cz = (
        Z_CEILING
        + Z_ROOM_FLOOR
    ) / 2.0

    return make_box(
        name,
        cx,
        cy,
        cz,
        wall_length,
        SAFETY_WALL_THICKNESS,
        height,
        yaw
    )


# ============================================================
# MAIN SAFETY NODE
# ============================================================

class SafetyEnvironment(Node):

    def __init__(self):

        super().__init__("safety_environment")

        self.client = self.create_client(
            ApplyPlanningScene,
            "/apply_planning_scene"
        )

        print("Waiting for /apply_planning_scene...")

        self.client.wait_for_service()


    def run(self):

        objects = []

        c1, c2, c3, c4 = CORNERS


        # ====================================================
        # BIN REFERENCE FRAME
        # ====================================================

        center_x = sum(
            p[0] for p in CORNERS
        ) / 4.0

        center_y = sum(
            p[1] for p in CORNERS
        ) / 4.0

        # Local X follows C2 -> C3
        bin_yaw = math.atan2(
            c3[1] - c2[1],
            c3[0] - c2[0]
        )


        long_1 = math.hypot(
            c3[0] - c2[0],
            c3[1] - c2[1]
        )

        long_2 = math.hypot(
            c4[0] - c1[0],
            c4[1] - c1[1]
        )

        short_1 = math.hypot(
            c2[0] - c1[0],
            c2[1] - c1[1]
        )

        short_2 = math.hypot(
            c3[0] - c4[0],
            c3[1] - c4[1]
        )

        bin_x = (
            long_1 + long_2
        ) / 2.0

        bin_y = (
            short_1 + short_2
        ) / 2.0


        area = polygon_area(CORNERS)

        bin_height = (
            Z_BIN_TOP
            + BIN_WALL_EXTRA_HEIGHT
            - Z_BIN_BOTTOM
        )

        bin_z_center = (
            Z_BIN_TOP
            + BIN_WALL_EXTRA_HEIGHT
            + Z_BIN_BOTTOM
        ) / 2.0


        # ====================================================
        # BIN WALLS
        # ====================================================

        edges = [
            (c1, c2),
            (c2, c3),
            (c3, c4),
            (c4, c1)
        ]

        for i, (p1, p2) in enumerate(edges):

            x1, y1 = p1
            x2, y2 = p2

            dx = x2 - x1
            dy = y2 - y1

            length = math.hypot(dx, dy)

            ux = dx / length
            uy = dy / length

            if area > 0:
                nx = uy
                ny = -ux
            else:
                nx = -uy
                ny = ux

            cx = (
                (x1 + x2) / 2.0
                + nx
                * BIN_WALL_THICKNESS / 2.0
            )

            cy = (
                (y1 + y2) / 2.0
                + ny
                * BIN_WALL_THICKNESS / 2.0
            )

            yaw = math.atan2(
                dy,
                dx
            )

            objects.append(
                make_box(
                    f"bin_wall_{i+1}",
                    cx,
                    cy,
                    bin_z_center,
                    length,
                    BIN_WALL_THICKNESS,
                    bin_height,
                    yaw
                )
            )


        # ====================================================
        # BIN CORNER FILLERS
        # ====================================================

        for i in range(4):

            prev_i = (i - 1) % 4
            next_i = (i + 1) % 4

            corner = CORNERS[i]
            prev_corner = CORNERS[prev_i]
            next_corner = CORNERS[next_i]

            dx1 = corner[0] - prev_corner[0]
            dy1 = corner[1] - prev_corner[1]

            l1 = math.hypot(
                dx1,
                dy1
            )

            ux1 = dx1 / l1
            uy1 = dy1 / l1


            dx2 = next_corner[0] - corner[0]
            dy2 = next_corner[1] - corner[1]

            l2 = math.hypot(
                dx2,
                dy2
            )

            ux2 = dx2 / l2
            uy2 = dy2 / l2


            if area > 0:

                n1x = uy1
                n1y = -ux1

                n2x = uy2
                n2y = -ux2

            else:

                n1x = -uy1
                n1y = ux1

                n2x = -uy2
                n2y = ux2


            corner_x = (
                corner[0]
                + (n1x + n2x)
                * BIN_WALL_THICKNESS / 2.0
            )

            corner_y = (
                corner[1]
                + (n1y + n2y)
                * BIN_WALL_THICKNESS / 2.0
            )


            objects.append(
                make_box(
                    f"bin_corner_{i+1}",
                    corner_x,
                    corner_y,
                    bin_z_center,
                    BIN_WALL_THICKNESS,
                    BIN_WALL_THICKNESS,
                    bin_height,
                    bin_yaw
                )
            )


        # ====================================================
        # BIN FLOOR
        # ====================================================

        objects.append(
            make_box(
                "bin_floor",
                center_x,
                center_y,
                Z_BIN_BOTTOM
                - BIN_FLOOR_THICKNESS / 2.0,
                bin_x
                + 2.0 * BIN_WALL_THICKNESS,
                bin_y
                + 2.0 * BIN_WALL_THICKNESS,
                BIN_FLOOR_THICKNESS,
                bin_yaw
            )
        )


        # ====================================================
        # RAISED FLOOR OUTSIDE BIN
        # ====================================================

        floor_z = (
            Z_ROOM_FLOOR
            - ROOM_FLOOR_THICKNESS / 2.0
        )


        sx = (
            WORLD_X - bin_x
        ) / 2.0

        sy = WORLD_Y


        # Left
        lx = -(
            bin_x / 2.0
            + sx / 2.0
        )

        wx, wy = rotate_local_to_world(
            center_x,
            center_y,
            lx,
            0.0,
            bin_yaw
        )

        objects.append(
            make_box(
                "room_floor_left",
                wx,
                wy,
                floor_z,
                sx,
                sy,
                ROOM_FLOOR_THICKNESS,
                bin_yaw
            )
        )


        # Right
        lx = (
            bin_x / 2.0
            + sx / 2.0
        )

        wx, wy = rotate_local_to_world(
            center_x,
            center_y,
            lx,
            0.0,
            bin_yaw
        )

        objects.append(
            make_box(
                "room_floor_right",
                wx,
                wy,
                floor_z,
                sx,
                sy,
                ROOM_FLOOR_THICKNESS,
                bin_yaw
            )
        )


        # Bottom/top strips around bin hole
        sx2 = bin_x

        sy2 = (
            WORLD_Y - bin_y
        ) / 2.0


        ly = -(
            bin_y / 2.0
            + sy2 / 2.0
        )

        wx, wy = rotate_local_to_world(
            center_x,
            center_y,
            0.0,
            ly,
            bin_yaw
        )

        objects.append(
            make_box(
                "room_floor_bottom",
                wx,
                wy,
                floor_z,
                sx2,
                sy2,
                ROOM_FLOOR_THICKNESS,
                bin_yaw
            )
        )


        ly = (
            bin_y / 2.0
            + sy2 / 2.0
        )

        wx, wy = rotate_local_to_world(
            center_x,
            center_y,
            0.0,
            ly,
            bin_yaw
        )

        objects.append(
            make_box(
                "room_floor_top",
                wx,
                wy,
                floor_z,
                sx2,
                sy2,
                ROOM_FLOOR_THICKNESS,
                bin_yaw
            )
        )


        # ====================================================
        # CEILING
        # ====================================================

        objects.append(
            make_box(
                "ceiling",
                center_x,
                center_y,
                Z_CEILING
                + CEILING_THICKNESS / 2.0,
                WORLD_X,
                WORLD_Y,
                CEILING_THICKNESS,
                bin_yaw
            )
        )


        # ====================================================
        # POLE
        # ====================================================

        pole1 = world_to_local(
            POLE_SIDE_12[0],
            POLE_SIDE_12[1],
            center_x,
            center_y,
            bin_yaw
        )

        pole2 = world_to_local(
            POLE_SIDE_14[0],
            POLE_SIDE_14[1],
            center_x,
            center_y,
            bin_yaw
        )


        pole_size_x = (
            POLE_TOWARD
            + POLE_AWAY
        )

        pole_size_y = (
            POLE_TOWARD
            + POLE_AWAY
        )


        pole_local_x = (
            pole1[0]
            + (
                POLE_AWAY
                - POLE_TOWARD
            ) / 2.0
        )

        pole_local_y = (
            pole2[1]
            - (
                POLE_AWAY
                - POLE_TOWARD
            ) / 2.0
        )


        pole_x, pole_y = rotate_local_to_world(
            center_x,
            center_y,
            pole_local_x,
            pole_local_y,
            bin_yaw
        )


        objects.append(
            make_box(
                "pole",
                pole_x,
                pole_y,
                (
                    Z_ROOM_FLOOR
                    + Z_CEILING
                ) / 2.0,
                pole_size_x,
                pole_size_y,
                Z_CEILING
                - Z_ROOM_FLOOR,
                bin_yaw
            )
        )


        # ====================================================
        # PHYSICAL PARTIAL WALL
        # ====================================================

        wall_inner_x = (
            WALL_INNER_1[0]
            + WALL_INNER_2[0]
        ) / 2.0

        wall_inner_y = (
            WALL_INNER_1[1]
            + WALL_INNER_2[1]
        ) / 2.0


        inner_local = world_to_local(
            wall_inner_x,
            wall_inner_y,
            center_x,
            center_y,
            bin_yaw
        )

        edge_local = world_to_local(
            WALL_EDGE[0],
            WALL_EDGE[1],
            center_x,
            center_y,
            bin_yaw
        )


        physical_wall_thickness = (
            WALL_TOWARD
            + WALL_AWAY
        )


        physical_wall_x = (
            inner_local[0]
            + (
                WALL_AWAY
                - WALL_TOWARD
            ) / 2.0
        )


        physical_wall_start_y = (
            edge_local[1]
            - WALL_TOWARD
        )


        physical_wall_y = (
            physical_wall_start_y
            + PHYSICAL_WALL_LENGTH / 2.0
        )


        wall_x, wall_y = rotate_local_to_world(
            center_x,
            center_y,
            physical_wall_x,
            physical_wall_y,
            bin_yaw
        )


        objects.append(
            make_box(
                "physical_partial_wall",
                wall_x,
                wall_y,
                (
                    Z_ROOM_FLOOR
                    + Z_CEILING
                ) / 2.0,
                physical_wall_thickness,
                PHYSICAL_WALL_LENGTH,
                Z_CEILING
                - Z_ROOM_FLOOR,
                bin_yaw
            )
        )


        # ====================================================
        # VIRTUAL WALL 1
        #
        # Outside C1-C2
        # ====================================================

        dx = C2[0] - C1[0]
        dy = C2[1] - C1[1]

        length = math.hypot(dx, dy)

        # Outside is approximately negative X
        outward_x = dy / length
        outward_y = -dx / length

        objects.append(
            make_virtual_wall(
                "safety_wall_C1_C2",
                C1,
                C2,
                outward_x,
                outward_y,
                gap=FAR_EDGE_SAFETY_GAP,
            )
        )


        # ====================================================
        # VIRTUAL WALL 2
        #
        # Outside C2-C3
        # ====================================================

        dx = C3[0] - C2[0]
        dy = C3[1] - C2[1]

        length = math.hypot(dx, dy)

        # Outside is approximately negative Y
        outward_x = dy / length
        outward_y = -dx / length

        objects.append(
            make_virtual_wall(
                "safety_wall_C2_C3",
                C2,
                C3,
                outward_x,
                outward_y
            )
        )


        # ====================================================
        # VIRTUAL WALL 3
        #
        # Parallel to C1-C4.
        # Near face taken from the measured point.
        # This is on the positive-Y side.
        # ====================================================

        dx14 = C4[0] - C1[0]
        dy14 = C4[1] - C1[1]

        length14 = math.hypot(
            dx14,
            dy14
        )

        ux14 = dx14 / length14
        uy14 = dy14 / length14

        # Positive-Y side normal
        nx14 = -uy14
        ny14 = ux14

        # Make sure normal actually points roughly +Y
        if ny14 < 0:
            nx14 *= -1
            ny14 *= -1


        wall3_length = (
            length14
            + 2.0 * SAFETY_END_MARGIN
        )

        wall3_yaw = math.atan2(
            dy14,
            dx14
        )


        # NEW_WALL_POINT represents the near face.
        # Put box center half its thickness farther outward.
        wall3_center_x = (
            NEW_WALL_POINT[0]
            + nx14
            * SAFETY_WALL_THICKNESS / 2.0
        )

        wall3_center_y = (
            NEW_WALL_POINT[1]
            + ny14
            * SAFETY_WALL_THICKNESS / 2.0
        )


        objects.append(
            make_box(
                "safety_wall_C1_C4_far",
                wall3_center_x,
                wall3_center_y,
                (
                    Z_ROOM_FLOOR
                    + Z_CEILING
                ) / 2.0,
                wall3_length,
                SAFETY_WALL_THICKNESS,
                Z_CEILING
                - Z_ROOM_FLOOR,
                wall3_yaw
            )
        )


        # ====================================================
        # APPLY SCENE
        # ====================================================

        scene = PlanningScene()
        scene.is_diff = True

        scene.world.collision_objects = objects

        # Visual appearance only.
        # This does NOT change collision geometry or safety.
        object_colors = []

        for obj in objects:
            color = ObjectColor()
            color.id = obj.id

            color.color = ColorRGBA()
            color.color.r = 0.20
            color.color.g = 0.90
            color.color.b = 0.20
            color.color.a = 0.12

            if obj.id == "safety_wall_C1_C2" and os.environ.get("KUKA_HIGHLIGHT_FAR_WALL") == "1":
                color.color.r = 1.0
                color.color.g = 0.35
                color.color.b = 0.05
                color.color.a = 0.55

            object_colors.append(color)

        scene.object_colors = object_colors


        req = ApplyPlanningScene.Request()
        req.scene = scene


        future = self.client.call_async(req)

        rclpy.spin_until_future_complete(
            self,
            future
        )


        result = future.result()


        print()
        print("==========================================")
        print("SAFETY ENVIRONMENT")
        print("==========================================")

        print(f"Bin bottom       : {Z_BIN_BOTTOM:.4f} m")
        print(f"Outside floor    : {Z_ROOM_FLOOR:.4f} m")
        print(f"Bin top          : {Z_BIN_TOP:.4f} m")
        print(f"Ceiling          : {Z_CEILING:.4f} m")

        print()
        print("Included:")
        print("  Bin floor")
        print("  4 bin walls")
        print("  4 bin corner fillers")
        print("  Raised floor outside bin")
        print("  Ceiling")
        print("  Pole")
        print("  Physical partial wall")
        print("  Virtual wall outside C1-C2")
        print("  Virtual wall outside C2-C3")
        print("  Virtual wall parallel to C1-C4")

        print()
        print(
            "Virtual wall extension: "
            f"{SAFETY_END_MARGIN:.1f} m EACH END"
        )

        print()

        if result and result.success:

            print(
                "SUCCESS - safety environment loaded."
            )

        else:

            print(
                "ERROR - SAFETY ENVIRONMENT NOT LOADED."
            )

        print("==========================================")


def main():

    rclpy.init()

    node = SafetyEnvironment()

    try:

        node.run()

    finally:

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
