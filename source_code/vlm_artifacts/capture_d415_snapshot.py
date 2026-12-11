#!/usr/bin/env python3
"""Capture a few aligned D415 RGB/depth pairs without touching robot interfaces."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--serial", default="000000000000")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(args.serial)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    try:
        device = profile.get_device()
        depth_sensor = device.first_depth_sensor()
        depth_scale = float(depth_sensor.get_depth_scale())
        firmware = device.get_info(rs.camera_info.firmware_version)

        for _ in range(30):
            pipeline.wait_for_frames(5000)

        for index in range(args.count):
            frames = align.process(pipeline.wait_for_frames(5000))
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                raise RuntimeError("Missing aligned color or depth frame")

            color = np.asanyarray(color_frame.get_data())
            depth = np.asanyarray(depth_frame.get_data())
            stamp = time.strftime("%Y%m%d_%H%M%S")
            stem = f"d415_{stamp}_{index:02d}"
            rgb_path = args.output / f"{stem}_rgb.png"
            depth_path = args.output / f"{stem}_depth_mm.png"
            meta_path = args.output / f"{stem}_meta.json"

            intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
            depth_mm = np.rint(depth.astype(np.float64) * depth_scale * 1000.0).astype(np.uint16)
            if not cv2.imwrite(str(rgb_path), color):
                raise RuntimeError(f"Failed to write {rgb_path}")
            if not cv2.imwrite(str(depth_path), depth_mm):
                raise RuntimeError(f"Failed to write {depth_path}")

            metadata = {
                "serial": args.serial,
                "firmware": firmware,
                "depth_scale_m": depth_scale,
                "frame_number_color": int(color_frame.get_frame_number()),
                "frame_number_depth": int(depth_frame.get_frame_number()),
                "timestamp_color_ms": float(color_frame.get_timestamp()),
                "timestamp_depth_ms": float(depth_frame.get_timestamp()),
                "width": int(intrinsics.width),
                "height": int(intrinsics.height),
                "fx": float(intrinsics.fx),
                "fy": float(intrinsics.fy),
                "ppx": float(intrinsics.ppx),
                "ppy": float(intrinsics.ppy),
                "model": str(intrinsics.model),
                "coeffs": [float(value) for value in intrinsics.coeffs],
                "rgb_path": str(rgb_path),
                "depth_mm_path": str(depth_path),
            }
            meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            print(json.dumps(metadata))
            time.sleep(0.15)
    finally:
        pipeline.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
