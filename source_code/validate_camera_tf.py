#!/usr/bin/env python3

import cv2
import numpy as np
import pyrealsense2 as rs
import rclpy
import tf2_ros

from rclpy.time import Time


rclpy.init()
node = rclpy.create_node('validate_camera_tf')

tf_buffer = tf2_ros.Buffer()
tf_listener = tf2_ros.TransformListener(tf_buffer, node)


print('Waiting for calibrated TF...')

while True:
    try:
        transform = tf_buffer.lookup_transform(
            'base_link',
            'camera_color_optical_frame',
            Time()
        )
        break
    except Exception:
        rclpy.spin_once(node, timeout_sec=0.1)


print('TF found.')


# -------- Quaternion -> rotation matrix --------

q = transform.transform.rotation

x = q.x
y = q.y
z = q.z
w = q.w

R = np.array([
    [
        1 - 2*y*y - 2*z*z,
        2*x*y - 2*z*w,
        2*x*z + 2*y*w
    ],
    [
        2*x*y + 2*z*w,
        1 - 2*x*x - 2*z*z,
        2*y*z - 2*x*w
    ],
    [
        2*x*z - 2*y*w,
        2*y*z + 2*x*w,
        1 - 2*x*x - 2*y*y
    ]
])

t = np.array([
    transform.transform.translation.x,
    transform.transform.translation.y,
    transform.transform.translation.z
])


# -------- RealSense --------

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


def mouse_callback(event, px, py, flags, param):
    global clicked

    if event == cv2.EVENT_LBUTTONDOWN:
        clicked = (px, py)


cv2.namedWindow('Validation')
cv2.setMouseCallback('Validation', mouse_callback)

print()
print('====================================')
print('VALIDATION READY')
print('Click any visible physical point')
print('Q = quit')
print('NO ROBOT MOTION IS PERFORMED')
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

        image = np.asanyarray(color_frame.get_data())

        cv2.putText(
            image,
            'Click point | Q=quit',
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow('Validation', image)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        if clicked is None:
            rclpy.spin_once(node, timeout_sec=0)
            continue

        u, v = clicked
        clicked = None

        depths = []

        for yy in range(max(0, v-3), min(480, v+4)):
            for xx in range(max(0, u-3), min(640, u+4)):

                d = depth_frame.get_distance(xx, yy)

                if d > 0:
                    depths.append(d)

        if not depths:
            print('No valid depth at clicked point.')
            continue

        depth = float(np.median(depths))

        intr = (
            depth_frame.profile
            .as_video_stream_profile()
            .intrinsics
        )

        camera_xyz = np.array(
            rs.rs2_deproject_pixel_to_point(
                intr,
                [u, v],
                depth
            )
        )

        base_xyz = R @ camera_xyz + t

        print()
        print('====================================')
        print('VALIDATION POINT')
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
            'Depth samples:',
            len(depths),
            '/ 49'
        )

        print('====================================')
        print()


finally:

    pipeline.stop()
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()
