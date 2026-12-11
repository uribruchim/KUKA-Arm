"""Offline tests for the VLM UI safety boundary and capture contract."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

import vlm_ui_backend as backend


class VLMUIBackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make_capture(self, count=12):
        capture = self.root / "capture"
        capture.mkdir()
        for index in range(count):
            stem = f"frame_{index:02d}"
            rgb = capture / f"{stem}_rgb.png"
            depth = capture / f"{stem}_depth_mm.png"
            meta = capture / f"{stem}_meta.json"
            Image.new("RGB", (8, 6), "red").save(rgb)
            Image.new("I;16", (8, 6), 1000).save(depth)
            meta.write_text(json.dumps({
                "width": 8,
                "height": 6,
                "rgb_path": str(rgb),
                "depth_mm_path": str(depth),
            }))
        return capture

    def test_capture_requires_twelve_paired_readable_triplets(self):
        with self.assertRaisesRegex(ValueError, "Need 12 paired"):
            backend.validate_capture_set(self.make_capture(11))

    def test_capture_contract_accepts_consistent_triplets(self):
        result = backend.validate_capture_set(self.make_capture())
        self.assertEqual(len(result.frame_stems), 12)
        self.assertEqual((result.width, result.height), (8, 6))

    def test_target_label_is_generic_not_a_manual_vocabulary(self):
        self.assertEqual(
            backend._target_label("Please extract the strange violet widget."),
            "strange violet widget",
        )

    def test_hebrew_is_explicitly_rejected_in_validated_english_build(self):
        with self.assertRaisesRegex(ValueError, "Hebrew translation is not enabled"):
            backend._english_request("מצא את הכדור")

    def test_occluder_ranking_rejects_merged_masks_and_prefers_coverage(self):
        candidates = []
        left = (0, 0, 9, 19)
        right = (11, 0, 20, 19)
        for candidate_id, rectangles in (
            ("merged", [left, right]),
            ("small", [(22, 0, 27, 9)]),
            ("left", [left]),
            ("right", [right]),
        ):
            mask = Image.new("L", (30, 30))
            for rectangle in rectangles:
                ImageDraw.Draw(mask).rectangle(rectangle, fill=255)
            path = self.root / f"{candidate_id}.png"
            mask.save(path)
            candidates.append({"candidate_id": candidate_id, "mask_path": path, "score": 0.5})

        self.assertEqual(
            backend._rank_occluders(candidates),
            ["left", "right", "small"],
        )

    def test_mock_preview_stops_before_subprocess_without_geometry(self):
        with self.assertRaisesRegex(ValueError, "Compute and review geometry"):
            backend.run_mock_preview({"run_dir": str(self.root)})

    def test_mock_controller_gate_fails_closed(self):
        def runner(command, timeout):
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="not running")

        ready, detail = backend.mock_controller_ready(runner)
        self.assertFalse(ready)
        self.assertIn("not running", detail)

    def test_preview_decision_records_current_execution_boundary(self):
        with patch.object(backend, "ARTIFACT_ROOT", self.root):
            run_dir = backend.new_run_dir("test")
            state = {
                "run_dir": str(run_dir),
                "instruction": "Find the orange ball.",
                "reviewed_candidate_id": "obj_01",
                "geometry_path": str(run_dir / "geometry.json"),
                "execution_capability": backend.EXECUTION_CAPABILITY,
            }
            path = Path(backend.record_decision(state, "approved_for_mock_preview"))
            decision = json.loads(path.read_text())
            self.assertEqual(
                decision["execution_capability"], "explicit_double_approval"
            )
            self.assertEqual(decision["decision"], "approved_for_mock_preview")

    def test_physical_arm_requires_preview_review_and_exact_confirmation(self):
        plan = self.root / "plan.json"
        plan.write_text('{"schema":"kuka_vlm_frozen_plan_v1"}')
        state = {"run_dir": str(self.root), "frozen_plan_path": str(plan)}
        for reviewed, confirmation in ((False, "EXECUTE"), (True, "execute")):
            with self.assertRaisesRegex(ValueError, "type EXECUTE exactly"):
                backend.arm_physical_execution(state, reviewed, confirmation)

        armed = backend.arm_physical_execution(state, True, "EXECUTE")
        authorization = Path(armed["physical_authorization_path"])
        payload = json.loads(authorization.read_text())
        self.assertEqual(payload["decision"], "execute_physical_once")
        self.assertEqual(payload["plan_sha256"], backend._sha256(plan))

    def test_physical_execute_is_blocked_without_one_shot_authorization(self):
        plan = self.root / "plan.json"
        plan.write_text('{"schema":"kuka_vlm_frozen_plan_v1"}')
        with self.assertRaisesRegex(ValueError, "not armed"):
            backend.execute_physical_once({
                "run_dir": str(self.root),
                "frozen_plan_path": str(plan),
            })

    def test_occluder_uses_the_same_preview_and_approval_gates(self):
        state = {
            "selection_role": "occluder",
            "reviewed_candidate_id": "obj_02",
            "run_dir": str(self.root),
        }
        with self.assertRaisesRegex(ValueError, "successful RViz preview"):
            backend.arm_physical_execution(state, True, "EXECUTE")

        plan = self.root / "frozen_contact.json"
        plan.write_text(json.dumps({
            "schema": "kuka_vlm_frozen_plan_v2",
            "object_id": "obj_02",
            "contact_validation": {"spec": {"physical_contact_enabled": True}},
            "route_validation": {
                "pole_separation_m": backend.PICK_POLE_CLEARANCE_M,
                "a6_max_delta_deg": backend.PICK_A6_MAX_DELTA_DEG,
            },
        }))
        state["frozen_plan_path"] = str(plan)
        with self.assertRaisesRegex(ValueError, "type EXECUTE exactly"):
            backend.arm_physical_execution(state, False, "EXECUTE")
        armed = backend.arm_physical_execution(state, True, "EXECUTE")
        authorization = Path(armed["physical_authorization_path"])
        payload = json.loads(authorization.read_text())
        self.assertEqual(payload["candidate_id"], "obj_02")
        self.assertEqual(payload["plan_sha256"], backend._sha256(plan))

    def test_unverified_contact_plan_cannot_be_armed(self):
        plan = self.root / "contact.json"
        plan.write_text(json.dumps({
            "schema": "kuka_vlm_frozen_plan_v2",
            "contact_validation": {"spec": {"physical_contact_enabled": False}},
        }))
        for role in ("target", "occluder"):
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "locked until calibration"):
                backend.arm_physical_execution({
                    "run_dir": str(self.root),
                    "frozen_plan_path": str(plan),
                    "selection_role": role,
                }, True, "EXECUTE")


if __name__ == "__main__":
    unittest.main()
