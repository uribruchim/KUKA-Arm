#!/usr/bin/env python3

import math
import re
import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo, JointState
from moveit_msgs.srv import GetPositionFK
from py_openshowvar import openshowvar


class Collector(Node):

    def __init__(self):
        super().__init__('calibration_collector')

        self.rgb = None
        self.depth = None
        self.info = None

        self.create_subscription(
            Image, '/camera/camera/color/image_raw',
            self.rgb_cb, 10)

        self.create_subscription(
            Image,
            '/camera/camera/aligned_depth_to_color/image_raw',
            self.depth_cb, 10)

        self.create_subscription(
            CameraInfo, '/camera/camera/color/camera_info',
            self.info_cb, 10)

        self.fk = self.create_client(
            GetPositionFK, '/compute_fk')

        self.kuka = openshowvar(
            ip='192.0.2.1', port=7000)

        cv2.namedWindow('Calibration')
        cv2.setMouseCallback('Calibration', self.click)

        print('READY - click a sticker')

    def rgb_cb(self, msg):

        a = np.frombuffer(msg.data, dtype=np.uint8)

        if msg.encoding == 'rgb8':
            a = a.reshape(msg.height, msg.width, 3)
            self.rgb = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
        else:
            self.rgb = a.reshape(msg.height, msg.width, 3)

    def depth_cb(self, msg):

        if msg.encoding == '16UC1':
            a = np.frombuffer(msg.data, dtype=np.uint16)
        elif msg.encoding == '32FC1':
            a = np.frombuffer(msg.data, dtype=np.float32)
        else:
            print('Unknown depth encoding:', msg.encoding)
            return

        self.depth = a.reshape(msg.height, msg.width)

    def info_cb(self, msg):
        self.info = msg

    def click(self, event, u, v, flags, param):

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if self.depth is None or self.info is None:
            print('Waiting for depth/camera info...')
            return

        patch = self.depth[
            max(0,v-3):v+4,
            max(0,u-3):u+4
        ].astype(float)

        valid = patch[
            np.isfinite(patch) & (patch > 0)
        ]

        if len(valid) == 0:
            print('No valid depth here')
            return

        z = float(np.median(valid))

        if self.depth.dtype == np.uint16:
            z /= 1000.0

        fx = self.info.k[0]
        fy = self.info.k[4]
        cx = self.info.k[2]
        cy = self.info.k[5]

        x = (u-cx) * z / fx
        y = (v-cy) * z / fy

        print()
        print('PIXEL:', u, v)
        print('CAMERA XYZ [m]:',
              round(x,6), round(y,6), round(z,6))

        raw = self.kuka.read('$AXIS_ACT')
        if isinstance(raw, bytes):
            raw = raw.decode()

        axes = []

        for i in range(1,7):
            m = re.search(
                rf'A{i}\s+([-0-9.]+)', raw)
            axes.append(float(m.group(1)))

        print('KUKA AXES [deg]:')
        print([round(a,4) for a in axes])

        req = GetPositionFK.Request()
        req.header.frame_id = 'base_link'
        req.fk_link_names = ['vacuum_tcp']

        req.robot_state.joint_state = JointState(
            name=[
                'joint_1','joint_2','joint_3',
                'joint_4','joint_5','joint_6'
            ],
            position=[
                math.radians(a) for a in axes
            ])

        future = self.fk.call_async(req)
        future.add_done_callback(self.fk_done)

    def fk_done(self, future):

        result = future.result()
        p = result.pose_stamped[0].pose.position

        print('BASE XYZ [m]:',
              round(p.x,6),
              round(p.y,6),
              round(p.z,6))

        print('==============================')


rclpy.init()
node = Collector()

while rclpy.ok():

    rclpy.spin_once(node, timeout_sec=0.01)

    if node.rgb is not None:
        cv2.imshow('Calibration', node.rgb)
        cv2.waitKey(1)

cv2.destroyAllWindows()
