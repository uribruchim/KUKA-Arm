#!/usr/bin/env python3
"""Evaluate mask-constrained surface geometry from saved aligned D415 frames."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pyrealsense2 as rs

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surface_target import estimate_grasp_candidates_from_mask
from vlm_contracts import InstanceMask


class SavedDepthFrame:
    def __init__(self, depth_mm):
        self.depth_mm = np.asarray(depth_mm, dtype=np.uint16)

    def get_width(self):
        return int(self.depth_mm.shape[1])

    def get_height(self):
        return int(self.depth_mm.shape[0])

    def get_distance(self, u, v):
        return float(self.depth_mm[int(v), int(u)]) / 1000.0


def make_intrinsics(metadata):
    intrinsics = rs.intrinsics()
    intrinsics.width = int(metadata["width"])
    intrinsics.height = int(metadata["height"])
    intrinsics.fx = float(metadata["fx"])
    intrinsics.fy = float(metadata["fy"])
    intrinsics.ppx = float(metadata["ppx"])
    intrinsics.ppy = float(metadata["ppy"])
    intrinsics.model = rs.distortion.inverse_brown_conrady
    intrinsics.coeffs = [float(value) for value in metadata["coeffs"]]
    return intrinsics


def candidate_to_json(candidate):
    return {
        "object_id": candidate.object_id,
        "source_frame_id": candidate.source_frame_id,
        "rank": candidate.rank,
        "pixel_uv": list(candidate.pixel_uv),
        "clicked_depth_m": candidate.clicked_depth_m,
        "surface_point_base": candidate.surface_point_base.tolist(),
        "normal_base": candidate.normal_base.tolist(),
        "approach_point_base": candidate.approach_point_base.tolist(),
        "plane_rms_m": candidate.plane_rms_m,
        "inlier_count": candidate.inlier_count,
        "raw_count": candidate.raw_count,
        "inlier_ratio": candidate.inlier_ratio,
        "planarity_ratio": candidate.planarity_ratio,
        "temporal_valid_frames": candidate.temporal_valid_frames,
        "temporal_total_frames": candidate.temporal_total_frames,
        "temporal_normal_inlier_frames": candidate.temporal_normal_inlier_frames,
        "normal_median_deviation_deg": candidate.normal_median_deviation_deg,
        "normal_p90_deviation_deg": candidate.normal_p90_deviation_deg,
        "mask_clearance_px": candidate.mask_clearance_px,
        "mask_clearance_m": candidate.mask_clearance_m,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-dir", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--object-id", required=True)
    parser.add_argument("--crop", default="380,195,590,480")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    depth_paths = sorted(args.capture_dir.glob("*_depth_mm.png"))
    meta_paths = sorted(args.capture_dir.glob("*_meta.json"))
    if len(depth_paths) < 12 or not meta_paths:
        raise RuntimeError("Need at least 12 saved depth frames and metadata.")

    metadata = json.loads(meta_paths[0].read_text(encoding="utf-8"))
    depth_frames = []
    for path in depth_paths[:12]:
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise RuntimeError(f"Failed to read {path}")
        depth_frames.append(SavedDepthFrame(depth))

    crop_mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
    if crop_mask is None:
        raise RuntimeError(f"Failed to read {args.mask}")
    x1, y1, x2, y2 = [int(value) for value in args.crop.split(",")]
    if crop_mask.shape != (y2 - y1, x2 - x1):
        raise ValueError(
            f"Crop mask shape {crop_mask.shape} does not match crop {args.crop}."
        )
    full_mask = np.zeros((int(metadata["height"]), int(metadata["width"])), dtype=bool)
    full_mask[y1:y2, x1:x2] = crop_mask > 0
    instance_mask = InstanceMask(
        args.object_id,
        str(metadata["frame_number_depth"]),
        full_mask,
    )
    candidates = estimate_grasp_candidates_from_mask(
        depth_frames,
        make_intrinsics(metadata),
        instance_mask,
        max_candidates=3,
    )

    result = {
        "capture_dir": str(args.capture_dir),
        "mask": str(args.mask),
        "crop_xyxy": [x1, y1, x2, y2],
        "candidates": [candidate_to_json(candidate) for candidate in candidates],
        "limitations": [
            "Mask clearance is projected geometry, not a verified suction footprint.",
            "No 3D approach-cylinder clearance against neighbouring loose objects is proven.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
