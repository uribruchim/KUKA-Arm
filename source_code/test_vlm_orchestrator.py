"""Offline unit tests for the VLM pipeline state machine and safety boundary."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from vlm_orchestrator import (
    OfflineVLMOrchestrator,
    PipelineRequest,
    PipelineStatus,
    PlanningStatus,
)


class FakeRunner:
    def __init__(self, selection_status="selected", approval_mask_escape=False, occluder_ids=()):
        self.selection_status = selection_status
        self.approval_mask_escape = approval_mask_escape
        self.occluder_ids = list(occluder_ids)
        self.commands = []

    def __call__(self, command, timeout_seconds):
        command = list(command)
        self.commands.append((command, timeout_seconds))
        script = Path(command[1]).name
        if script == "run_grounded_masks.py":
            output = Path(command[command.index("--output") + 1])
            output.mkdir(parents=True, exist_ok=True)
            mask = output / "mask.png"
            mask.write_bytes(b"mask")
            contact = output / "candidate_contact_sheet.png"
            contact.write_bytes(b"image")
            masked_contact = output / "candidate_masked_contact_sheet.png"
            masked_contact.write_bytes(b"image")
            scene_crop = output / "scene_crop.png"
            scene_crop.write_bytes(b"image")
            mask_value = Path(output.parent / "escaped.png") if self.approval_mask_escape else mask
            if self.approval_mask_escape:
                mask_value.write_bytes(b"mask")
            (output / "results.json").write_text(json.dumps({
                "candidate_contact_sheet": str(contact),
                "candidate_masked_contact_sheet": str(masked_contact),
                "scene_crop": str(scene_crop),
                "detections": [{
                    "candidate_id": "obj_00",
                    "mask_path": str(mask_value),
                }],
            }))
        elif script == "run_candidate_selector.py":
            output = Path(command[command.index("--output") + 1])
            output.mkdir(parents=True, exist_ok=True)
            object_id = "obj_00" if self.selection_status == "selected" else None
            (output / "results.json").write_text(json.dumps({
                "results": [{
                    "valid": True,
                    "parsed": {
                        "status": self.selection_status,
                        "object_id": object_id,
                        "reason": "fake result",
                        "occluder_ids": self.occluder_ids,
                    },
                }],
            }))
        elif script == "run_offline_mask_geometry.py":
            output = Path(command[command.index("--output") + 1])
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"candidates": [{
                "rank": 1,
                "mask_clearance_m": 0.012,
            }]}))
        elif script == "vlm_geometry_to_rviz.py":
            pass
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


class OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.capture = self.root / "capture"
        self.capture.mkdir()
        (self.capture / "frame_rgb.png").write_bytes(b"rgb")
        (self.capture / "frame_meta.json").write_text("{}")
        for index in range(12):
            (self.capture / f"frame_{index:02d}_depth_mm.png").write_bytes(b"depth")

    def request(self, **overrides):
        values = {
            "instruction": "Find Iron Man",
            "capture_dir": self.capture,
            "output_dir": self.root / "output",
            "proposal_labels": ("an Iron Man figure",),
        }
        values.update(overrides)
        return PipelineRequest(**values)

    def test_successful_offline_pipeline_returns_typed_contact_result(self):
        runner = FakeRunner()
        venv_python = Path("/tmp/test_vlm_env/bin/python")
        result = OfflineVLMOrchestrator(
            python=venv_python,
            runner=runner,
        ).run(self.request())

        self.assertEqual(result.status, PipelineStatus.CONTACT_ATTEMPT)
        self.assertEqual(result.selected_object_id, "obj_00")
        self.assertEqual(result.planning_status, PlanningStatus.NOT_REQUESTED)
        self.assertTrue(result.physical_execution_blocked)
        self.assertEqual(len(runner.commands), 3)
        self.assertEqual(Path(runner.commands[0][0][0]), venv_python)
        self.assertEqual(Path(runner.commands[1][0][0]), venv_python)
        self.assertEqual(Path(runner.commands[2][0][0]), Path("/usr/bin/python3"))

    def test_absent_target_stops_before_geometry(self):
        runner = FakeRunner(selection_status="absent")
        result = OfflineVLMOrchestrator(runner=runner).run(self.request())

        self.assertEqual(result.status, PipelineStatus.TARGET_ABSENT)
        self.assertEqual(len(runner.commands), 2)

    def test_absent_target_retains_only_known_occluders_when_requested(self):
        runner = FakeRunner(
            selection_status="absent",
            occluder_ids=["obj_99", "obj_00", {}, "obj_00"],
        )
        result = OfflineVLMOrchestrator(runner=runner).run(
            self.request(suggest_occluders=True)
        )
        self.assertEqual(result.status, PipelineStatus.TARGET_ABSENT)
        self.assertIsNone(result.selected_object_id)
        self.assertEqual(result.occluder_ids, ["obj_00"])
        self.assertIn("--suggest-occluders", runner.commands[1][0])
        self.assertEqual(len(runner.commands), 2)

    def test_ambiguous_target_stops_before_geometry(self):
        runner = FakeRunner(selection_status="ambiguous")
        result = OfflineVLMOrchestrator(runner=runner).run(self.request())

        self.assertEqual(result.status, PipelineStatus.TARGET_AMBIGUOUS)
        self.assertEqual(len(runner.commands), 2)

    def test_visible_target_without_candidate_is_not_reported_absent(self):
        runner = FakeRunner(selection_status="not_proposed")
        result = OfflineVLMOrchestrator(runner=runner).run(self.request())

        self.assertEqual(result.status, PipelineStatus.TARGET_NOT_PROPOSED)
        self.assertEqual(len(runner.commands), 2)

    def test_mask_outside_artifact_directory_is_rejected(self):
        runner = FakeRunner(approval_mask_escape=True)
        result = OfflineVLMOrchestrator(runner=runner).run(self.request())

        self.assertEqual(result.status, PipelineStatus.MASK_INVALID)
        self.assertEqual(len(runner.commands), 2)

    def test_operator_approval_is_recorded_but_execution_stays_blocked(self):
        runner = FakeRunner()
        result = OfflineVLMOrchestrator(runner=runner).run(
            self.request(operator_approved=True)
        )

        self.assertEqual(result.status, PipelineStatus.PHYSICAL_EXECUTION_BLOCKED)
        self.assertTrue(result.operator_approved)
        self.assertTrue(result.physical_execution_blocked)
        flattened = " ".join(part for command, _ in runner.commands for part in command)
        self.assertNotIn("--execute", flattened)
        self.assertEqual(len(runner.commands), 3)

    def test_preview_uses_only_rviz_preview_stage(self):
        runner = FakeRunner()
        result = OfflineVLMOrchestrator(runner=runner).run(
            self.request(request_preview=True)
        )

        self.assertEqual(result.status, PipelineStatus.PREVIEW_READY)
        self.assertEqual(result.planning_status, PlanningStatus.PREVIEW_READY)
        self.assertEqual(Path(runner.commands[-1][0][1]).name, "vlm_geometry_to_rviz.py")
        self.assertNotIn("--execute", runner.commands[-1][0])


if __name__ == "__main__":
    unittest.main()
