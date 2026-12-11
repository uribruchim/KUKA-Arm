"""Synthetic offline tests for VLM contracts and mask-constrained geometry."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

import surface_target as geometry
from vlm_contracts import (
    GraspCandidate,
    InstanceMask,
    ObjectSelection,
    SelectionStatus,
)


class FakeDepthFrame:
    def __init__(self, depths):
        self.depths = np.asarray(depths, dtype=float)

    def get_width(self):
        return int(self.depths.shape[1])

    def get_height(self):
        return int(self.depths.shape[0])

    def get_distance(self, u, v):
        return float(self.depths[int(v), int(u)])


INTRINSICS = NS(fx=100.0, fy=100.0, ppx=40.0, ppy=40.0)


def fake_deproject(intrinsics, pixel, depth):
    u, v = pixel
    return [
        (float(u) - intrinsics.ppx) * float(depth) / intrinsics.fx,
        (float(v) - intrinsics.ppy) * float(depth) / intrinsics.fy,
        float(depth),
    ]


def depth_frames(depths):
    return [
        FakeDepthFrame(np.array(depths, dtype=float, copy=True))
        for _ in range(geometry.TEMPORAL_FRAME_COUNT)
    ]


class ContractTests(unittest.TestCase):
    def test_selection_requires_id_only_when_selected(self):
        selected = ObjectSelection(
            instruction="find Iron Man",
            status=SelectionStatus.SELECTED,
            object_id="obj_1",
        )
        self.assertEqual(selected.object_id, "obj_1")

        with self.assertRaises(ValueError):
            ObjectSelection("find it", SelectionStatus.SELECTED)
        with self.assertRaises(ValueError):
            ObjectSelection(
                "find it",
                SelectionStatus.NOT_FOUND,
                object_id="obj_1",
            )

    def test_instance_mask_is_boolean_nonempty_and_read_only(self):
        mask = InstanceMask("obj_1", "frame_7", np.eye(3, dtype=bool))
        self.assertFalse(mask.pixels.flags.writeable)
        with self.assertRaises(TypeError):
            InstanceMask("obj_1", "frame_7", np.ones((3, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            InstanceMask("obj_1", "frame_7", np.zeros((3, 3), dtype=bool))


class MaskGeometryTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(
            geometry.rs,
            "rs2_deproject_pixel_to_point",
            side_effect=fake_deproject,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_mask_constrained_collector_excludes_every_outside_pixel(self):
        depths = np.full((50, 50), 0.505, dtype=float)
        mask = np.zeros_like(depths, dtype=bool)
        mask[10:31, 10:31] = True
        depths[mask] = 0.500
        frames = depth_frames(depths)

        points = geometry._collect_temporal_median_points_base(
            frames,
            INTRINSICS,
            20,
            20,
            0.500,
            pixel_mask=mask,
        )

        self.assertEqual(len(points), int(np.count_nonzero(mask)))

    def test_legacy_click_wrapper_matches_unmasked_internal_estimator(self):
        depths = np.full((80, 80), 0.500, dtype=float)
        frames = depth_frames(depths)

        legacy = geometry.estimate_surface_target(
            frames,
            INTRINSICS,
            40,
            40,
        )
        internal = geometry._estimate_surface_target_at_pixel(
            frames,
            INTRINSICS,
            40,
            40,
            pixel_mask=None,
        )

        self.assertEqual(legacy.pixel_u, internal.pixel_u)
        self.assertEqual(legacy.pixel_v, internal.pixel_v)
        self.assertEqual(legacy.raw_count, internal.raw_count)
        self.assertAlmostEqual(legacy.plane_rms_m, internal.plane_rms_m)
        np.testing.assert_allclose(
            legacy.surface_point_base,
            internal.surface_point_base,
        )
        np.testing.assert_allclose(legacy.normal_base, internal.normal_base)
        np.testing.assert_allclose(
            legacy.approach_point_base,
            internal.approach_point_base,
        )

    def test_mask_api_returns_finite_ranked_surface_candidate(self):
        depths = np.full((80, 80), 0.500, dtype=float)
        mask_pixels = np.zeros_like(depths, dtype=bool)
        mask_pixels[12:68, 12:68] = True
        mask = InstanceMask("iron_man", "frame_12", mask_pixels)

        candidates = geometry.estimate_grasp_candidates_from_mask(
            depth_frames(depths),
            INTRINSICS,
            mask,
            max_candidates=2,
        )

        self.assertGreaterEqual(len(candidates), 1)
        first = candidates[0]
        self.assertIsInstance(first, GraspCandidate)
        self.assertEqual(first.object_id, "iron_man")
        self.assertEqual(first.rank, 1)
        self.assertEqual((first.pixel_u, first.pixel_v), first.pixel_uv)
        self.assertGreater(first.mask_clearance_m, 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(first.normal_base)), 1.0)
        np.testing.assert_allclose(
            first.approach_point_base,
            first.surface_point_base
            + geometry.APPROACH_DISTANCE_M * first.normal_base,
        )

    def test_bad_first_region_falls_back_and_ranking_is_deterministic(self):
        depths = np.zeros((70, 110), dtype=float)
        mask_pixels = np.zeros_like(depths, dtype=bool)
        mask_pixels[10:43, 8:41] = True
        mask_pixels[10:43, 65:98] = True
        depths[10:43, 65:98] = 0.500
        mask = InstanceMask("obj", "frame_fallback", mask_pixels)
        frames = depth_frames(depths)

        first_run = geometry.estimate_grasp_candidates_from_mask(
            frames,
            INTRINSICS,
            mask,
            max_candidates=2,
        )
        second_run = geometry.estimate_grasp_candidates_from_mask(
            frames,
            INTRINSICS,
            mask,
            max_candidates=2,
        )

        self.assertTrue(first_run)
        self.assertTrue(all(candidate.pixel_uv[0] >= 65 for candidate in first_run))
        self.assertEqual(
            [(candidate.rank, candidate.pixel_uv) for candidate in first_run],
            [(candidate.rank, candidate.pixel_uv) for candidate in second_run],
        )

    def test_optional_clearance_threshold_fails_closed(self):
        depths = np.full((80, 80), 0.500, dtype=float)
        mask_pixels = np.zeros_like(depths, dtype=bool)
        mask_pixels[20:60, 20:60] = True
        mask = InstanceMask("obj", "frame_clearance", mask_pixels)

        with self.assertRaisesRegex(RuntimeError, "No valid planar grasp"):
            geometry.estimate_grasp_candidates_from_mask(
                depth_frames(depths),
                INTRINSICS,
                mask,
                minimum_mask_clearance_m=1.0,
            )

    def test_mask_shape_mismatch_is_rejected(self):
        mask = InstanceMask(
            "obj",
            "frame_bad_shape",
            np.ones((10, 10), dtype=bool),
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            geometry.estimate_grasp_candidates_from_mask(
                depth_frames(np.full((80, 80), 0.500)),
                INTRINSICS,
                mask,
            )


if __name__ == "__main__":
    unittest.main()
