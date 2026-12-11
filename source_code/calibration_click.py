#!/usr/bin/env python3

import math
import re
import csv
import os
import cv2
import numpy as np
import pyrealsense2 as rs
import rclpy

from sensor_msgs.msg import JointState
from moveit_msgs.srv import GetPositionFK
from py_openshowvar import openshowvar


CSV_PATH = os.path.expanduser('~/calibration_points.csv')


# ---------- ROS / MoveIt ----------
rclpy.init()
node = rclpy.create_node('calibration_click')

fk = node.create_client(GetPositionFK, '/compute_fk')

print('Waiting for MoveIt FK...')

while not fk.wait_for_service(timeout_sec=1.0):
    print('Still waiting for /compute_fk...')


def get_robot_base_xyz():

    kuka = openshowvar(
        ip='192.0.2.1',
        port=7000
    )

    raw = kuka.read('$AXIS_ACT')

    if isinstance(raw, bytes):
        raw = raw.decode()

    axes = []

    for i in range(1, 7):

        m = re.search(
            rf'A{i}\s+([-0-9.]+)',
            raw
        )

        if not m:
            raise RuntimeError(f'Could not parse A{i}')

        axes.append(float(m.group(1)))

    req = GetPositionFK.Request()
    req.header.frame_id = 'base_link'
    req.fk_link_names = ['vacuum_tcp']

    req.robot_state.joint_state = JointState(
        name=[
            'joint_1',
            'joint_2',
            'joint_3',
            'joint_4',
            'joint_5',
            'joint_6'
        ],
        position=[
            math.radians(a) for a in axes
        ]
    )

    future = fk.call_async(req)
    rclpy.spin_until_future_complete(node, future)

    result = future.result()

    if result is None:
        raise RuntimeError('FK failed')

    p = result.pose_stamped[0].pose.position

    return axes, (p.x, p.y, p.z)


# ---------- RealSense ----------
pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(
    rs.stream.depth,
    640, 480,
    rs.format.z16,
    30
)

config.enable_stream(
    rs.stream.color,
    640, 480,
    rs.format.bgr8,
    30
)

print('Starting RealSense...')

pipeline.start(config)

align = rs.align(rs.stream.color)

clicked = None
saved_robot = None
point_id = 2


def mouse_callback(event, x, y, flags, param):

    global clicked

    if event == cv2.EVENT_LBUTTONDOWN:
        clicked = (x, y)


cv2.namedWindow('Calibration')
cv2.setMouseCallback(
    'Calibration',
    mouse_callback
)


if not os.path.exists(CSV_PATH):

    with open(CSV_PATH, 'w', newline='') as f:

        writer = csv.writer(f)

        writer.writerow([
            'point_id',
            'pixel_u',
            'pixel_v',
            'camera_x',
            'camera_y',
            'camera_z',
            'base_x',
            'base_y',
            'base_z',
            'A1',
            'A2',
            'A3',
            'A4',
            'A5',
            'A6'
        ])


print()
print('====================================')
print('READY')
print('S = save current robot position')
print('Then move arm out of camera view')
print('Then click same sticker')
print('Q = quit')
print('====================================')
print()


try:

    while True:

        frames = pipeline.wait_for_frames()
        aligned = align.process(frames)

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        image = np.asanyarray(
            color_frame.get_data()
        )

        display = image.copy()

        status = (
            'ROBOT SAVED - click sticker'
            if saved_robot is not None
            else 'Touch sticker, then press S'
        )

        cv2.putText(
            display,
            status,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            'Calibration',
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        if key == ord('s'):

            try:

                axes, base_xyz = get_robot_base_xyz()

                saved_robot = {
                    'axes': axes,
                    'base_xyz': base_xyz
                }

                print()
                print('ROBOT POSITION SAVED')
                print(
                    'BASE XYZ [m]:',
                    round(base_xyz[0], 6),
                    round(base_xyz[1], 6),
                    round(base_xyz[2], 6)
                )

                print(
                    'KUKA AXES [deg]:',
                    [round(a, 4) for a in axes]
                )

                print('Now move arm away and click same sticker.')
                print()

            except Exception as e:

                print()
                print('ERROR saving robot position:')
                print(e)
                print()

        if clicked is None:
            continue

        u, v = clicked
        clicked = None

        if saved_robot is None:

            print()
            print('IGNORED CLICK: press S first to save robot position.')
            print()

            continue

        depths = []

        for yy in range(max(0, v - 3), min(480, v + 4)):

            for xx in range(max(0, u - 3), min(640, u + 4)):

                d = depth_frame.get_distance(xx, yy)

                if d > 0:
                    depths.append(d)

        if not depths:

            print()
            print('ERROR: no valid depth at clicked point')
            print()

            continue

        depth = float(np.median(depths))

        intr = (
            depth_frame.profile
            .as_video_stream_profile()
            .intrinsics
        )

        camera_xyz = rs.rs2_deproject_pixel_to_point(
            intr,
            [u, v],
            depth
        )

        axes = saved_robot['axes']
        base_xyz = saved_robot['base_xyz']

        with open(CSV_PATH, 'a', newline='') as f:

            writer = csv.writer(f)

            writer.writerow([
                point_id,
                u,
                v,
                camera_xyz[0],
                camera_xyz[1],
                camera_xyz[2],
                base_xyz[0],
                base_xyz[1],
                base_xyz[2],
                *axes
            ])

        print()
        print('====================================')
        print(f'POINT #{point_id} SAVED')
        print('PIXEL:', u, v)

        print(
            'CAMERA XYZ [m]:',
            round(camera_xyz[0], 6),
            round(camera_xyz[1], 6),
            round(camera_xyz[2], 6)
        )

        print(
            'BASE XYZ [m]:',
            round(base_xyz[0], 6),
            round(base_xyz[1], 6),
            round(base_xyz[2], 6)
        )

        print(
            'Valid depth pixels:',
            len(depths),
            '/ 49'
        )

        print('Saved to:', CSV_PATH)
        print('====================================')
        print()

        point_id += 1
        saved_robot = None


finally:

    pipeline.stop()
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()
