#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pyrealsense2 as rs

SERIAL = "000000000000"

from surface_target import camera_point_to_base


def fit_wall_line(points):
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Click at least two valid points on the wall line.")
    xy = np.asarray(points, dtype=float)[:, :2]
    center = xy.mean(axis=0)
    _, _, axes = np.linalg.svd(xy - center, full_matrices=False)
    direction = axes[0]
    offsets = (xy - center) @ direction
    if np.ptp(offsets) < 0.15:
        raise ValueError("Click points at least 15 cm apart.")
    residuals = np.linalg.norm(xy - center - offsets[:, None] * direction, axis=1)
    error = float(residuals.max())
    if error > 0.02:
        raise ValueError(f"Points deviate by {error * 1000:.0f} mm. Click along one straight edge.")
    return {
        "frame_id": "base_link",
        "endpoints_xy_m": [
            (center + offset * direction).tolist()
            for offset in (offsets.min(), offsets.max())
        ],
        "max_fit_error_m": error,
        "samples_xyz_m": np.asarray(points).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Measure RealSense clicks in KUKA BASE.")
    parser.add_argument("--wall", type=Path, metavar="OUTPUT",
                        help="Save clicked points as a candidate vertical wall line")
    args = parser.parse_args()
    points = []
    pixels = []
    status = "Click along the wall | S save | U undo | R reset | Q exit"
    latest_depth = None

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(SERIAL)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    intrinsics = (
        profile.get_stream(rs.stream.color)
        .as_video_stream_profile()
        .get_intrinsics()
    )

    def click(event, u, v, flags, param):
        nonlocal status

        if event != cv2.EVENT_LBUTTONDOWN or latest_depth is None:
            return

        values = []

        for yy in range(max(0, v-3), min(480, v+4)):
            for xx in range(max(0, u-3), min(640, u+4)):
                d = latest_depth.get_distance(xx, yy)
                if d > 0:
                    values.append(d)

        if len(values) < 25 or latest_depth.get_distance(u, v) <= 0:
            status = "No reliable depth at click"
            print(status)
            return

        depth = float(np.median(values))

        camera = np.array(
            rs.rs2_deproject_pixel_to_point(
                intrinsics,
                [u, v],
                depth
            ),
            dtype=float
        )

        base = camera_point_to_base(camera)
        if args.wall:
            points.append(base)
            pixels.append((u, v))
            status = f"{len(points)} points | S save | U undo | R reset | Q exit"

        print()
        print("====================================")
        print("PIXEL:", u, v)
        print(
            "CAMERA XYZ [m]:",
            f"{camera[0]:.6f}",
            f"{camera[1]:.6f}",
            f"{camera[2]:.6f}"
        )
        print(
            "BASE XYZ [m]:",
            f"{base[0]:.6f}",
            f"{base[1]:.6f}",
            f"{base[2]:.6f}"
        )
        print("====================================")


    cv2.namedWindow("Measure")
    cv2.setMouseCallback("Measure", click)

    print(status if args.wall else "Click points to measure. Q = quit.")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)

            depth = frames.get_depth_frame()
            color = frames.get_color_frame()

            if not depth or not color:
                continue

            latest_depth = depth

            image = np.asanyarray(color.get_data())
            if args.wall:
                image = image.copy()
                for index, pixel in enumerate(pixels, 1):
                    cv2.circle(image, pixel, 5, (0, 255, 255), -1)
                    cv2.putText(image, str(index), (pixel[0] + 7, pixel[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(image, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("Measure", image)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if args.wall and key == ord("u") and points:
                points.pop()
                pixels.pop()
                status = f"{len(points)} points | S save | U undo | R reset | Q exit"
            if args.wall and key == ord("r"):
                points.clear()
                pixels.clear()
                status = "Click along the wall | S save | U undo | R reset | Q exit"
            if args.wall and key == ord("s"):
                try:
                    wall = fit_wall_line(points)
                    with tempfile.NamedTemporaryFile(
                        mode="w", dir=args.wall.parent, delete=False
                    ) as output:
                        json.dump(wall, output, indent=2)
                        output.write("\n")
                    os.replace(output.name, args.wall)
                    print(f"Wall measurement saved to {args.wall}", flush=True)
                    break
                except (ValueError, OSError) as error:
                    status = str(error)
                    print(status, flush=True)

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
