"""Offline tests for the VLM axial-contact contract."""

import math
from pathlib import Path
from types import SimpleNamespace
import unittest

from axial_contact import (
    AxialContactSpec,
    build_validated_axial_contact_segment,
    load_contact_spec,
)


def pose(z):
    return SimpleNamespace(
        header=SimpleNamespace(frame_id="base_link"),
        pose=SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0, z=float(z)),
            orientation=SimpleNamespace(x=1.0, y=0.0, z=0.0, w=0.0),
        ),
    )


class FakeMoveIt:
    def solve_ik(self, _seed, target, avoid_collisions=True):
        self.assert_true = avoid_collisions
        travel_m = 0.52 - float(target.pose.position.z)
        deg = [travel_m * 100.0, 0.0, 10.0, 0.0, 0.0, 0.0]
        return [math.radians(v) for v in deg]

    def is_state_valid(self, _joints):
        return True

    def compute_fk(self, joints):
        deg0 = math.degrees(float(joints[0]))
        return pose(0.52 - deg0 / 100.0)


class AxialContactTests(unittest.TestCase):
    def test_shipped_config_previews_contact_but_locks_physical_execution(self):
        spec = load_contact_spec(Path("/home/lab/vlm_contact_config.json"))
        self.assertEqual(spec.requested_compression_m, 0.020)
        self.assertFalse(spec.physical_contact_enabled)
        self.assertEqual(spec.verified_physical_compression_limit_m, 0.0)

    def test_compression_above_preview_limit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "exceeds the preview limit"):
            AxialContactSpec(
                requested_compression_m=0.021,
                preview_compression_limit_m=0.020,
            ).validate()

    def test_segment_is_monotonic_and_retracts_exactly(self):
        spec = AxialContactSpec(
            requested_compression_m=0.004,
            preview_compression_limit_m=0.020,
            cartesian_step_m=0.002,
            max_lateral_deviation_m=0.0005,
            max_axis_error_deg=0.5,
        )
        start = [0.0, 0.0, 10.0, 0.0, 0.0, 0.0]
        result = build_validated_axial_contact_segment(
            moveit=FakeMoveIt(),
            start_deg=start,
            target_pose=pose(0.52),
            surface_point_base=[0.0, 0.0, 0.50],
            outward_normal_base=[0.0, 0.0, 1.0],
            max_driver_delta_deg=20.0,
            spec=spec,
        )
        self.assertAlmostEqual(result.final_axial_travel_m, 0.024, places=4)
        self.assertEqual(
            result.retract_waypoints_deg,
            list(reversed([start] + result.insertion_waypoints_deg[:-1])),
        )
        self.assertLessEqual(result.max_lateral_deviation_m, 1e-9)


if __name__ == "__main__":
    unittest.main()
