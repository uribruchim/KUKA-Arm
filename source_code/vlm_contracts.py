#!/usr/bin/env python3

"""Robot-independent data contracts for local VLM perception and geometry."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Optional, Tuple

import numpy as np


class SelectionStatus(str, Enum):
    SELECTED = "selected"
    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"
    ERROR = "error"


@dataclass(frozen=True)
class ObjectSelection:
    instruction: str
    status: SelectionStatus
    object_id: Optional[str] = None
    reason: str = ""

    def __post_init__(self):
        instruction = str(self.instruction).strip()
        if not instruction:
            raise ValueError("ObjectSelection instruction must not be empty.")
        object.__setattr__(self, "instruction", instruction)

        try:
            status = SelectionStatus(self.status)
        except ValueError as exc:
            raise ValueError(f"Unknown object-selection status: {self.status!r}") from exc
        object.__setattr__(self, "status", status)

        object_id = None if self.object_id is None else str(self.object_id).strip()
        if status is SelectionStatus.SELECTED:
            if not object_id:
                raise ValueError("A selected object must have a non-empty object_id.")
        elif object_id:
            raise ValueError(
                "Only a selected result may carry an object_id; "
                f"status is {status.value!r}."
            )
        object.__setattr__(self, "object_id", object_id)


@dataclass(frozen=True)
class InstanceMask:
    object_id: str
    source_frame_id: str
    pixels: np.ndarray

    def __post_init__(self):
        object_id = str(self.object_id).strip()
        source_frame_id = str(self.source_frame_id).strip()
        if not object_id:
            raise ValueError("InstanceMask object_id must not be empty.")
        if not source_frame_id:
            raise ValueError("InstanceMask source_frame_id must not be empty.")

        pixels = np.asarray(self.pixels)
        if pixels.ndim != 2:
            raise ValueError(
                f"InstanceMask pixels must be HxW; got shape {pixels.shape}."
            )
        if pixels.dtype != np.bool_:
            raise TypeError(
                f"InstanceMask pixels must have bool dtype; got {pixels.dtype}."
            )
        if not bool(np.any(pixels)):
            raise ValueError("InstanceMask must contain at least one selected pixel.")

        pixels = np.array(pixels, dtype=bool, copy=True)
        pixels.setflags(write=False)
        object.__setattr__(self, "object_id", object_id)
        object.__setattr__(self, "source_frame_id", source_frame_id)
        object.__setattr__(self, "pixels", pixels)


def _readonly_vector3(value, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite values.")
    vector = np.array(vector, dtype=float, copy=True)
    vector.setflags(write=False)
    return vector


@dataclass(frozen=True)
class GraspCandidate:
    """Geometry proposal only; this is not a planning or safety verdict."""

    object_id: str
    source_frame_id: str
    rank: int
    pixel_uv: Tuple[int, int]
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
    mask_clearance_px: float
    mask_clearance_m: float

    def __post_init__(self):
        object_id = str(self.object_id).strip()
        source_frame_id = str(self.source_frame_id).strip()
        if not object_id or not source_frame_id:
            raise ValueError("GraspCandidate IDs must not be empty.")
        if int(self.rank) < 1:
            raise ValueError("GraspCandidate rank must be at least 1.")

        if len(self.pixel_uv) != 2:
            raise ValueError("pixel_uv must contain (u, v).")
        pixel_uv = (int(self.pixel_uv[0]), int(self.pixel_uv[1]))

        surface = _readonly_vector3(self.surface_point_base, "surface_point_base")
        normal = _readonly_vector3(self.normal_base, "normal_base")
        approach = _readonly_vector3(self.approach_point_base, "approach_point_base")
        normal_norm = float(np.linalg.norm(normal))
        if abs(normal_norm - 1.0) > 1e-6:
            raise ValueError(
                f"normal_base must be unit length; norm is {normal_norm:.9f}."
            )

        finite_scalars = {
            "plane_rms_m": self.plane_rms_m,
            "inlier_ratio": self.inlier_ratio,
            "planarity_ratio": self.planarity_ratio,
            "clicked_depth_m": self.clicked_depth_m,
            "normal_median_deviation_deg": self.normal_median_deviation_deg,
            "normal_p90_deviation_deg": self.normal_p90_deviation_deg,
            "mask_clearance_px": self.mask_clearance_px,
            "mask_clearance_m": self.mask_clearance_m,
        }
        for name, value in finite_scalars.items():
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")

        if int(self.inlier_count) < 0 or int(self.raw_count) < int(self.inlier_count):
            raise ValueError("GraspCandidate point counts are inconsistent.")
        if not (
            0 <= int(self.temporal_valid_frames)
            <= int(self.temporal_total_frames)
        ):
            raise ValueError("GraspCandidate temporal frame counts are inconsistent.")
        if not (
            0 <= int(self.temporal_normal_inlier_frames)
            <= int(self.temporal_total_frames)
        ):
            raise ValueError("GraspCandidate temporal normal counts are inconsistent.")
        if not 0.0 <= float(self.inlier_ratio) <= 1.0:
            raise ValueError("inlier_ratio must be in [0, 1].")
        if float(self.mask_clearance_px) < 0.0 or float(self.mask_clearance_m) < 0.0:
            raise ValueError("Mask clearance must not be negative.")

        object.__setattr__(self, "object_id", object_id)
        object.__setattr__(self, "source_frame_id", source_frame_id)
        object.__setattr__(self, "rank", int(self.rank))
        object.__setattr__(self, "pixel_uv", pixel_uv)
        object.__setattr__(self, "surface_point_base", surface)
        object.__setattr__(self, "normal_base", normal)
        object.__setattr__(self, "approach_point_base", approach)

    @property
    def pixel_u(self):
        return self.pixel_uv[0]

    @property
    def pixel_v(self):
        return self.pixel_uv[1]
