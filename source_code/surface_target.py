#!/usr/bin/env python3

from dataclasses import dataclass
import math

import cv2
import numpy as np
import pyrealsense2 as rs

from vlm_contracts import GraspCandidate, InstanceMask


# ============================================================
# CALIBRATED CAMERA -> BASE TRANSFORM
# camera_color_optical_frame -> base_link
# p_base = R * p_camera + T
# ============================================================

R_BASE_FROM_CAMERA = np.array(
    [
        [0.02382172, -0.99952360, 0.01962392],
        [-0.99934296, -0.02434459, -0.02685131],
        [0.02731625, -0.01897138, -0.99944680],
    ],
    dtype=float,
)

T_BASE_FROM_CAMERA = np.array(
    [-0.35560609, -0.10648696, 1.02772653],
    dtype=float,
)


# ============================================================
# SURFACE ESTIMATION CONFIG
# ============================================================

APPROACH_DISTANCE_M = 0.020

# Spatial patch. A slightly larger patch gives the plane fit more
# leverage against millimetre-level D415 depth noise.
PATCH_RADIUS_PX = 15
CENTER_DEPTH_RADIUS_PX = 2
MIN_RAW_PATCH_POINTS = 150
MIN_PLANE_INLIERS = 100
MIN_INLIER_RATIO = 0.60

# Keep points close to the clicked depth so a patch crossing an object
# edge does not freely mix unrelated front/back surfaces.
LOCAL_DEPTH_BAND_M = 0.012

MIN_PLANE_DISTANCE_THRESHOLD_M = 0.0025
MAX_PLANE_DISTANCE_THRESHOLD_M = 0.0060
MAX_PLANE_RMS_M = 0.0035
MAX_PLANARITY_RATIO = 0.10
MIN_PLANE_SPREAD_M = 0.006
MAX_CLICK_TO_PLANE_DISTANCE_M = 0.010

# Temporal depth denoising.
#
# Instead of fitting one noisy plane per RealSense frame and comparing
# the resulting normals, each pixel in the local patch is temporally
# median-filtered first. One robust plane is then fitted to the resulting
# denoised 3D patch.
TEMPORAL_FRAME_COUNT = 12

# A pixel must contain valid depth in at least this fraction of the
# supplied frames. The absolute minimum also prevents very sparse
# temporal estimates.
MIN_TEMPORAL_PIXEL_SAMPLE_RATIO = 0.50
MIN_TEMPORAL_PIXEL_SAMPLES = 4

# Independent first-half / second-half temporal aggregates provide a
# final stability check without comparing twelve noisy single-frame
# normals.
MAX_TEMPORAL_HALF_NORMAL_DISAGREEMENT_DEG = 5.0


@dataclass(frozen=True)
class SurfaceTarget:
    pixel_u: int
    pixel_v: int
    clicked_depth_m: float
    surface_point_base: np.ndarray
    normal_base: np.ndarray
    approach_point_base: np.ndarray
    plane_rms_m: float
    inlier_count: int
    raw_count: int
    inlier_ratio: float
    planarity_ratio: float
    temporal_valid_frames: int
    temporal_total_frames: int
    temporal_normal_inlier_frames: int
    normal_median_deviation_deg: float
    normal_p90_deviation_deg: float


@dataclass
class _FramePlane:
    clicked_depth_m: float
    clicked_base: np.ndarray
    centroid: np.ndarray
    normal: np.ndarray
    inliers: np.ndarray
    raw_count: int
    inlier_count: int
    inlier_ratio: float
    plane_rms_m: float
    planarity_ratio: float


def camera_point_to_base(point_camera):
    point_camera = np.asarray(point_camera, dtype=float)
    return R_BASE_FROM_CAMERA @ point_camera + T_BASE_FROM_CAMERA


def _normalize(vector, name):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))

    if not math.isfinite(norm) or norm < 1e-12:
        raise RuntimeError(f"{name} is degenerate.")

    return vector / norm


def _median_depth(depth_frame, u, v, radius_px):
    width = depth_frame.get_width()
    height = depth_frame.get_height()
    values = []

    for dv in range(-radius_px, radius_px + 1):
        for du in range(-radius_px, radius_px + 1):
            px = u + du
            py = v + dv

            if not (0 <= px < width and 0 <= py < height):
                continue

            depth = float(depth_frame.get_distance(px, py))

            if depth > 0.0 and math.isfinite(depth):
                values.append(depth)

    if not values:
        raise RuntimeError("No valid depth around selected pixel.")

    return float(np.median(np.asarray(values, dtype=float)))


def _collect_local_points_base(depth_frame, intrinsics, u, v, reference_depth):
    width = depth_frame.get_width()
    height = depth_frame.get_height()
    points = []

    for dv in range(-PATCH_RADIUS_PX, PATCH_RADIUS_PX + 1):
        for du in range(-PATCH_RADIUS_PX, PATCH_RADIUS_PX + 1):
            px = u + du
            py = v + dv

            if not (0 <= px < width and 0 <= py < height):
                continue

            depth = float(depth_frame.get_distance(px, py))

            if not (depth > 0.0 and math.isfinite(depth)):
                continue

            if abs(depth - reference_depth) > LOCAL_DEPTH_BAND_M:
                continue

            camera_xyz = rs.rs2_deproject_pixel_to_point(
                intrinsics,
                [px, py],
                depth,
            )

            base_xyz = camera_point_to_base(camera_xyz)

            if np.all(np.isfinite(base_xyz)):
                points.append(base_xyz)

    if len(points) < MIN_RAW_PATCH_POINTS:
        raise RuntimeError(
            "only "
            f"{len(points)} local 3D samples remain; "
            f"need at least {MIN_RAW_PATCH_POINTS}"
        )

    return np.asarray(points, dtype=float)


def _fit_plane(points):
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    covariance = centered.T @ centered / max(len(points), 1)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    normal = _normalize(eigenvectors[:, 0], "Plane normal")
    return centroid, normal, eigenvalues


def _orient_normal_toward_camera(normal, centroid):
    normal = _normalize(normal, "Plane normal")
    toward_camera = T_BASE_FROM_CAMERA - centroid

    if float(np.dot(normal, toward_camera)) < 0.0:
        normal = -normal

    return normal


def _fit_single_frame(depth_frame, intrinsics, u, v):
    clicked_depth = _median_depth(
        depth_frame,
        u,
        v,
        CENTER_DEPTH_RADIUS_PX,
    )

    points = _collect_local_points_base(
        depth_frame,
        intrinsics,
        u,
        v,
        clicked_depth,
    )

    raw_count = len(points)

    centroid, normal, _ = _fit_plane(points)
    signed_distances = (points - centroid) @ normal

    median_distance = float(np.median(signed_distances))
    mad = float(np.median(np.abs(signed_distances - median_distance)))

    robust_sigma = 1.4826 * mad
    threshold = max(
        MIN_PLANE_DISTANCE_THRESHOLD_M,
        3.0 * robust_sigma,
    )
    threshold = min(
        threshold,
        MAX_PLANE_DISTANCE_THRESHOLD_M,
    )

    inlier_mask = np.abs(signed_distances) <= threshold
    inliers = points[inlier_mask]
    inlier_count = len(inliers)
    inlier_ratio = inlier_count / float(raw_count)

    if inlier_count < MIN_PLANE_INLIERS:
        raise RuntimeError(
            f"only {inlier_count}/{raw_count} plane inliers"
        )

    if inlier_ratio < MIN_INLIER_RATIO:
        raise RuntimeError(
            f"inlier ratio {inlier_ratio:.2f} below "
            f"{MIN_INLIER_RATIO:.2f}"
        )

    centroid, normal, eigenvalues = _fit_plane(inliers)
    normal = _orient_normal_toward_camera(normal, centroid)

    final_distances = (inliers - centroid) @ normal
    plane_rms = float(np.sqrt(np.mean(final_distances ** 2)))

    if plane_rms > MAX_PLANE_RMS_M:
        raise RuntimeError(
            "plane RMS "
            f"{plane_rms * 1000.0:.2f} mm exceeds "
            f"{MAX_PLANE_RMS_M * 1000.0:.1f} mm"
        )

    middle_eigenvalue = max(float(eigenvalues[1]), 1e-12)
    planarity_ratio = float(eigenvalues[0]) / middle_eigenvalue
    plane_spread = math.sqrt(middle_eigenvalue)

    if planarity_ratio > MAX_PLANARITY_RATIO:
        raise RuntimeError(
            "local points are not planar enough "
            f"(ratio {planarity_ratio:.3f})"
        )

    if plane_spread < MIN_PLANE_SPREAD_M:
        raise RuntimeError(
            "valid plane patch is too small "
            f"({plane_spread * 1000.0:.1f} mm spread)"
        )

    clicked_camera = rs.rs2_deproject_pixel_to_point(
        intrinsics,
        [u, v],
        clicked_depth,
    )
    clicked_base = camera_point_to_base(clicked_camera)

    click_plane_distance = float(np.dot(clicked_base - centroid, normal))

    if abs(click_plane_distance) > MAX_CLICK_TO_PLANE_DISTANCE_M:
        raise RuntimeError(
            "clicked point is "
            f"{abs(click_plane_distance) * 1000.0:.1f} mm "
            "from fitted local plane"
        )

    return _FramePlane(
        clicked_depth_m=float(clicked_depth),
        clicked_base=np.asarray(clicked_base, dtype=float),
        centroid=np.asarray(centroid, dtype=float),
        normal=np.asarray(normal, dtype=float),
        inliers=np.asarray(inliers, dtype=float),
        raw_count=int(raw_count),
        inlier_count=int(inlier_count),
        inlier_ratio=float(inlier_ratio),
        plane_rms_m=float(plane_rms),
        planarity_ratio=float(planarity_ratio),
    )


def _angle_deg(a, b):
    a = _normalize(a, "Normal A")
    b = _normalize(b, "Normal B")
    dot = min(1.0, max(-1.0, float(np.dot(a, b))))
    return math.degrees(math.acos(dot))


def _temporal_sample_requirement(frame_count):
    return min(
        frame_count,
        max(
            MIN_TEMPORAL_PIXEL_SAMPLES,
            int(math.ceil(
                MIN_TEMPORAL_PIXEL_SAMPLE_RATIO * frame_count
            )),
        ),
    )


def _temporal_median_depth(depth_frames, px, py):
    """
    Return the median valid depth for one pixel across several frames.

    Pixels without enough valid temporal observations are rejected.
    """
    required = _temporal_sample_requirement(len(depth_frames))
    values = []

    for depth_frame in depth_frames:
        depth = float(depth_frame.get_distance(px, py))

        if depth > 0.0 and math.isfinite(depth):
            values.append(depth)

    if len(values) < required:
        return None

    return float(np.median(np.asarray(values, dtype=float)))


def _temporal_center_depth(depth_frames, u, v, pixel_mask=None):
    """
    Robust clicked depth from a small spatial neighborhood after temporal
    median filtering.
    """
    first = depth_frames[0]
    width = first.get_width()
    height = first.get_height()
    values = []

    for dv in range(-CENTER_DEPTH_RADIUS_PX, CENTER_DEPTH_RADIUS_PX + 1):
        for du in range(-CENTER_DEPTH_RADIUS_PX, CENTER_DEPTH_RADIUS_PX + 1):
            px = u + du
            py = v + dv

            if not (0 <= px < width and 0 <= py < height):
                continue

            if pixel_mask is not None and not bool(pixel_mask[py, px]):
                continue

            depth = _temporal_median_depth(depth_frames, px, py)

            if depth is not None:
                values.append(depth)

    if not values:
        raise RuntimeError(
            "No temporally reliable depth around selected pixel."
        )

    return float(np.median(np.asarray(values, dtype=float)))


def _collect_temporal_median_points_base(
    depth_frames,
    intrinsics,
    u,
    v,
    reference_depth,
    pixel_mask=None,
):
    """
    Build ONE spatial 3D patch.

    Each pixel contributes at most one point, whose depth is the temporal
    median across the supplied aligned RealSense frames.
    """
    first = depth_frames[0]
    width = first.get_width()
    height = first.get_height()

    points = []

    for dv in range(-PATCH_RADIUS_PX, PATCH_RADIUS_PX + 1):
        for du in range(-PATCH_RADIUS_PX, PATCH_RADIUS_PX + 1):
            px = u + du
            py = v + dv

            if not (0 <= px < width and 0 <= py < height):
                continue

            if pixel_mask is not None and not bool(pixel_mask[py, px]):
                continue

            depth = _temporal_median_depth(depth_frames, px, py)

            if depth is None:
                continue

            # Avoid mixing unrelated front/back surfaces when the spatial
            # patch crosses an object edge.
            if abs(depth - reference_depth) > LOCAL_DEPTH_BAND_M:
                continue

            camera_xyz = rs.rs2_deproject_pixel_to_point(
                intrinsics,
                [px, py],
                depth,
            )

            base_xyz = camera_point_to_base(camera_xyz)

            if np.all(np.isfinite(base_xyz)):
                points.append(base_xyz)

    if len(points) < MIN_RAW_PATCH_POINTS:
        raise RuntimeError(
            "only "
            f"{len(points)} temporally reliable local 3D samples remain; "
            f"need at least {MIN_RAW_PATCH_POINTS}"
        )

    return np.asarray(points, dtype=float)


def _robust_plane_from_points(points):
    """
    Apply the same spatial robust-plane logic previously used for each
    individual frame, but to the temporally denoised patch.
    """
    raw_count = len(points)

    centroid, normal, _ = _fit_plane(points)
    signed_distances = (points - centroid) @ normal

    median_distance = float(np.median(signed_distances))
    mad = float(
        np.median(np.abs(signed_distances - median_distance))
    )

    robust_sigma = 1.4826 * mad

    threshold = max(
        MIN_PLANE_DISTANCE_THRESHOLD_M,
        3.0 * robust_sigma,
    )
    threshold = min(
        threshold,
        MAX_PLANE_DISTANCE_THRESHOLD_M,
    )

    inlier_mask = np.abs(signed_distances) <= threshold
    inliers = points[inlier_mask]

    inlier_count = len(inliers)
    inlier_ratio = inlier_count / float(max(raw_count, 1))

    if inlier_count < MIN_PLANE_INLIERS:
        raise RuntimeError(
            f"only {inlier_count}/{raw_count} plane inliers"
        )

    if inlier_ratio < MIN_INLIER_RATIO:
        raise RuntimeError(
            f"inlier ratio {inlier_ratio:.2f} below "
            f"{MIN_INLIER_RATIO:.2f}"
        )

    centroid, normal, eigenvalues = _fit_plane(inliers)
    normal = _orient_normal_toward_camera(normal, centroid)

    final_distances = (inliers - centroid) @ normal
    plane_rms = float(
        np.sqrt(np.mean(final_distances ** 2))
    )

    if plane_rms > MAX_PLANE_RMS_M:
        raise RuntimeError(
            "plane RMS "
            f"{plane_rms * 1000.0:.2f} mm exceeds "
            f"{MAX_PLANE_RMS_M * 1000.0:.1f} mm"
        )

    middle_eigenvalue = max(float(eigenvalues[1]), 1e-12)
    planarity_ratio = (
        float(eigenvalues[0]) / middle_eigenvalue
    )
    plane_spread = math.sqrt(middle_eigenvalue)

    if planarity_ratio > MAX_PLANARITY_RATIO:
        raise RuntimeError(
            "local points are not planar enough "
            f"(ratio {planarity_ratio:.3f})"
        )

    if plane_spread < MIN_PLANE_SPREAD_M:
        raise RuntimeError(
            "valid plane patch is too small "
            f"({plane_spread * 1000.0:.1f} mm spread)"
        )

    return (
        centroid,
        normal,
        eigenvalues,
        inliers,
        raw_count,
        inlier_count,
        inlier_ratio,
        plane_rms,
        planarity_ratio,
    )


def _aggregate_plane(depth_frames, intrinsics, u, v, pixel_mask=None):
    reference_depth = _temporal_center_depth(
        depth_frames,
        u,
        v,
        pixel_mask=pixel_mask,
    )

    points = _collect_temporal_median_points_base(
        depth_frames,
        intrinsics,
        u,
        v,
        reference_depth,
        pixel_mask=pixel_mask,
    )

    result = _robust_plane_from_points(points)

    return reference_depth, result


def _estimate_surface_target_at_pixel(
    depth_frames,
    intrinsics,
    u,
    v,
    pixel_mask=None,
):
    """
    Estimate the clicked surface from several freshly aligned depth frames.

    Temporal processing:
        frames
        -> per-pixel median depth
        -> one denoised 3D patch
        -> one robust plane fit

    A second stability check independently aggregates the first and second
    halves of the temporal window and verifies that those two denoised
    normals agree.

    The final normal points from the surface toward the overhead camera.
    The approach target is 20 mm outward along that normal.
    """

    if isinstance(depth_frames, (list, tuple)):
        frames = list(depth_frames)
    else:
        frames = [depth_frames]

    frames = [frame for frame in frames if frame is not None]

    if len(frames) < TEMPORAL_FRAME_COUNT:
        raise RuntimeError(
            "Surface estimate rejected: only "
            f"{len(frames)} temporal depth frames supplied; "
            f"need {TEMPORAL_FRAME_COUNT}."
        )

    frames = frames[:TEMPORAL_FRAME_COUNT]

    # --------------------------------------------------------
    # Final estimate from all temporally median-filtered frames
    # --------------------------------------------------------
    clicked_depth, full_result = _aggregate_plane(
        frames,
        intrinsics,
        u,
        v,
        pixel_mask=pixel_mask,
    )

    (
        centroid,
        normal,
        eigenvalues,
        inliers,
        raw_count,
        inlier_count,
        inlier_ratio,
        plane_rms,
        planarity_ratio,
    ) = full_result

    # --------------------------------------------------------
    # Stability check:
    # compare two independently denoised temporal aggregates.
    # This replaces comparison of twelve noisy single-frame normals.
    # --------------------------------------------------------
    split = len(frames) // 2

    _, first_result = _aggregate_plane(
        frames[:split],
        intrinsics,
        u,
        v,
        pixel_mask=pixel_mask,
    )

    _, second_result = _aggregate_plane(
        frames[split:],
        intrinsics,
        u,
        v,
        pixel_mask=pixel_mask,
    )

    first_normal = first_result[1]
    second_normal = second_result[1]

    half_disagreement = _angle_deg(
        first_normal,
        second_normal,
    )

    if half_disagreement > MAX_TEMPORAL_HALF_NORMAL_DISAGREEMENT_DEG:
        raise RuntimeError(
            "Surface estimate rejected: independently denoised temporal "
            f"halves disagree by {half_disagreement:.2f} deg; "
            f"maximum is "
            f"{MAX_TEMPORAL_HALF_NORMAL_DISAGREEMENT_DEG:.1f} deg."
        )

    half_deviations = np.asarray(
        [
            _angle_deg(first_normal, normal),
            _angle_deg(second_normal, normal),
        ],
        dtype=float,
    )

    median_deviation = float(np.median(half_deviations))
    p90_deviation = float(np.percentile(half_deviations, 90))

    # --------------------------------------------------------
    # Project the clicked pixel onto the final fitted plane
    # --------------------------------------------------------
    clicked_camera = rs.rs2_deproject_pixel_to_point(
        intrinsics,
        [u, v],
        clicked_depth,
    )

    clicked_base = camera_point_to_base(clicked_camera)

    click_plane_distance = float(
        np.dot(clicked_base - centroid, normal)
    )

    if abs(click_plane_distance) > MAX_CLICK_TO_PLANE_DISTANCE_M:
        raise RuntimeError(
            "clicked point is "
            f"{abs(click_plane_distance) * 1000.0:.1f} mm "
            "from fitted temporally denoised plane"
        )

    surface_point = clicked_base - click_plane_distance * normal
    approach_point = surface_point + APPROACH_DISTANCE_M * normal

    return SurfaceTarget(
        pixel_u=int(u),
        pixel_v=int(v),
        clicked_depth_m=float(clicked_depth),
        surface_point_base=np.asarray(surface_point, dtype=float),
        normal_base=np.asarray(normal, dtype=float),
        approach_point_base=np.asarray(approach_point, dtype=float),
        plane_rms_m=float(plane_rms),
        inlier_count=int(inlier_count),
        raw_count=int(raw_count),
        inlier_ratio=float(inlier_ratio),
        planarity_ratio=float(planarity_ratio),
        temporal_valid_frames=TEMPORAL_FRAME_COUNT,
        temporal_total_frames=TEMPORAL_FRAME_COUNT,
        temporal_normal_inlier_frames=TEMPORAL_FRAME_COUNT,
        normal_median_deviation_deg=median_deviation,
        normal_p90_deviation_deg=p90_deviation,
    )


def estimate_surface_target(depth_frames, intrinsics, u, v):
    """Legacy mouse-click surface estimator; behavior is intentionally unchanged."""
    return _estimate_surface_target_at_pixel(
        depth_frames,
        intrinsics,
        u,
        v,
        pixel_mask=None,
    )


def _validate_mask_against_depth_frames(instance_mask, depth_frames):
    if not isinstance(instance_mask, InstanceMask):
        raise TypeError("instance_mask must be an InstanceMask.")

    if isinstance(depth_frames, (list, tuple)):
        frames = [frame for frame in depth_frames if frame is not None]
    else:
        frames = [depth_frames] if depth_frames is not None else []

    if not frames:
        raise ValueError("At least one depth frame is required.")

    expected_shape = (
        int(frames[0].get_height()),
        int(frames[0].get_width()),
    )
    if instance_mask.pixels.shape != expected_shape:
        raise ValueError(
            "Instance mask shape does not match the aligned depth frame: "
            f"mask={instance_mask.pixels.shape}, depth={expected_shape}."
        )

    for index, frame in enumerate(frames[1:], start=1):
        shape = (int(frame.get_height()), int(frame.get_width()))
        if shape != expected_shape:
            raise ValueError(
                f"Depth frame {index} shape {shape} differs from "
                f"the first frame {expected_shape}."
            )

    return frames


def _mask_clearance_pixels(mask):
    """Distance to the nearest non-mask pixel, including the image boundary."""
    padded = np.pad(np.asarray(mask, dtype=np.uint8), 1, mode="constant")
    distances = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    return np.asarray(distances[1:-1, 1:-1], dtype=float)


def _rank_mask_seed_pixels(clearance_px, max_seed_count, minimum_spacing_px):
    ys, xs = np.nonzero(clearance_px > 0.0)
    if len(xs) == 0:
        return []

    values = clearance_px[ys, xs]
    order = np.lexsort((xs, ys, -values))
    selected = []

    for ordered_index in order:
        u = int(xs[ordered_index])
        v = int(ys[ordered_index])
        clearance = float(values[ordered_index])

        if any(
            math.hypot(u - other_u, v - other_v) < minimum_spacing_px
            for other_u, other_v, _ in selected
        ):
            continue

        selected.append((u, v, clearance))
        if len(selected) >= max_seed_count:
            break

    return selected


def _clearance_pixels_to_metres(clearance_px, depth_m, intrinsics):
    fx = float(getattr(intrinsics, "fx", 0.0))
    fy = float(getattr(intrinsics, "fy", 0.0))
    focal = max(fx, fy)
    if not (focal > 0.0 and math.isfinite(focal)):
        raise ValueError("Camera intrinsics must provide positive finite fx/fy.")
    return float(clearance_px) * float(depth_m) / focal


def estimate_grasp_candidates_from_mask(
    depth_frames,
    intrinsics,
    instance_mask,
    *,
    max_candidates=3,
    minimum_mask_clearance_m=None,
):
    """
    Estimate ranked local planar surface candidates inside one instance mask.

    `minimum_mask_clearance_m` is optional on purpose.  The project does not
    yet have a verified physical suction-contact radius, so the default only
    reports geometric mask clearance and does not claim cup compatibility.
    """
    frames = _validate_mask_against_depth_frames(instance_mask, depth_frames)

    max_candidates = int(max_candidates)
    if max_candidates < 1:
        raise ValueError("max_candidates must be at least 1.")

    if minimum_mask_clearance_m is not None:
        minimum_mask_clearance_m = float(minimum_mask_clearance_m)
        if not (
            minimum_mask_clearance_m >= 0.0
            and math.isfinite(minimum_mask_clearance_m)
        ):
            raise ValueError(
                "minimum_mask_clearance_m must be a finite non-negative value."
            )

    clearance_map = _mask_clearance_pixels(instance_mask.pixels)
    seeds = _rank_mask_seed_pixels(
        clearance_map,
        max_seed_count=max(max_candidates * 8, max_candidates),
        minimum_spacing_px=float(PATCH_RADIUS_PX),
    )
    if not seeds:
        raise RuntimeError("Instance mask contains no usable candidate pixels.")

    accepted = []
    rejected = []

    for u, v, clearance_px in seeds:
        try:
            reference_depth = _temporal_center_depth(
                frames[:TEMPORAL_FRAME_COUNT],
                u,
                v,
                pixel_mask=instance_mask.pixels,
            )
            clearance_m = _clearance_pixels_to_metres(
                clearance_px,
                reference_depth,
                intrinsics,
            )
            if (
                minimum_mask_clearance_m is not None
                and clearance_m < minimum_mask_clearance_m
            ):
                raise RuntimeError(
                    "mask clearance "
                    f"{clearance_m * 1000.0:.1f} mm is below required "
                    f"{minimum_mask_clearance_m * 1000.0:.1f} mm"
                )

            surface = _estimate_surface_target_at_pixel(
                frames,
                intrinsics,
                u,
                v,
                pixel_mask=instance_mask.pixels,
            )
            accepted.append((clearance_m, clearance_px, surface))
        except Exception as exc:
            rejected.append((u, v, str(exc)))

    if not accepted:
        details = "; ".join(
            f"({u},{v}): {reason}"
            for u, v, reason in rejected[:3]
        )
        raise RuntimeError(
            "No valid planar grasp candidate was found inside the instance "
            f"mask. {details}"
        )

    accepted.sort(
        key=lambda item: (
            -item[0],
            item[2].plane_rms_m,
            item[2].planarity_ratio,
            item[2].pixel_v,
            item[2].pixel_u,
        )
    )

    candidates = []
    for rank, (clearance_m, clearance_px, surface) in enumerate(
        accepted[:max_candidates],
        start=1,
    ):
        candidates.append(
            GraspCandidate(
                object_id=instance_mask.object_id,
                source_frame_id=instance_mask.source_frame_id,
                rank=rank,
                pixel_uv=(surface.pixel_u, surface.pixel_v),
                clicked_depth_m=surface.clicked_depth_m,
                surface_point_base=surface.surface_point_base,
                normal_base=surface.normal_base,
                approach_point_base=surface.approach_point_base,
                plane_rms_m=surface.plane_rms_m,
                inlier_count=surface.inlier_count,
                raw_count=surface.raw_count,
                inlier_ratio=surface.inlier_ratio,
                planarity_ratio=surface.planarity_ratio,
                temporal_valid_frames=surface.temporal_valid_frames,
                temporal_total_frames=surface.temporal_total_frames,
                temporal_normal_inlier_frames=(
                    surface.temporal_normal_inlier_frames
                ),
                normal_median_deviation_deg=(
                    surface.normal_median_deviation_deg
                ),
                normal_p90_deviation_deg=surface.normal_p90_deviation_deg,
                mask_clearance_px=clearance_px,
                mask_clearance_m=clearance_m,
            )
        )

    return candidates
