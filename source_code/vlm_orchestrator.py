#!/usr/bin/env python3
"""Offline-only orchestration for semantic selection and suction geometry.

This module deliberately coordinates isolated command-line stages instead of importing
CUDA models, ROS, MoveIt, OpenShowVar, or EthernetKRL.  Operator approval is recorded,
but physical execution is unconditionally blocked in this implementation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Callable, Optional, Sequence


DEFAULT_CROP = "380,195,590,480"
DEFAULT_PYTHON = Path("/home/lab/kuka_vlm_env/bin/python")
DEFAULT_SYSTEM_PYTHON = Path("/usr/bin/python3")
DEFAULT_DINO_MODEL = Path("/home/lab/vlm_artifacts/models/grounding-dino-tiny")
DEFAULT_SAM_MODEL = Path("/home/lab/vlm_artifacts/models/sam2.1-hiera-small")
DEFAULT_QWEN_MODEL = Path("/home/lab/vlm_artifacts/models/Qwen3-VL-4B-Instruct")
DEFAULT_YOLO_WORLD_MODEL = Path("/home/lab/yolov8l-worldv2.pt")
GROUNDING_SCRIPT = Path(
    "/home/lab/vlm_artifacts/qwen3_vl_4b/run_grounded_masks.py"
)
SELECTOR_SCRIPT = Path(
    "/home/lab/vlm_artifacts/qwen3_vl_4b/run_candidate_selector.py"
)
GEOMETRY_SCRIPT = Path("/home/lab/vlm_artifacts/run_offline_mask_geometry.py")
PREVIEW_SCRIPT = Path("/home/lab/vlm_geometry_to_rviz.py")


class PipelineStatus(str, Enum):
    TARGET_ABSENT = "target_absent"
    TARGET_NOT_PROPOSED = "target_not_proposed"
    TARGET_AMBIGUOUS = "target_ambiguous"
    SELECTION_ERROR = "selection_error"
    MASK_INVALID = "mask_invalid"
    GEOMETRY_ERROR = "geometry_error"
    POINT_ONLY = "point_only"
    CONTACT_ATTEMPT = "contact_attempt"
    SEAL_LIKELY = "seal_likely"
    PREVIEW_READY = "preview_ready"
    PLANNING_FAILED = "planning_failed"
    PHYSICAL_EXECUTION_BLOCKED = "physical_execution_blocked"
    INTERNAL_ERROR = "internal_error"


class PlanningStatus(str, Enum):
    NOT_REQUESTED = "not_requested"
    PREVIEW_READY = "preview_ready"
    FAILED = "failed"


@dataclass(frozen=True)
class PipelineRequest:
    instruction: str
    capture_dir: Path
    output_dir: Path
    proposal_labels: tuple[str, ...]
    crop: str = DEFAULT_CROP
    request_preview: bool = False
    operator_approved: bool = False
    suggest_occluders: bool = False

    def __post_init__(self):
        instruction = str(self.instruction).strip()
        if not instruction:
            raise ValueError("instruction must not be empty")
        labels = tuple(str(label).strip() for label in self.proposal_labels)
        if not labels or any(not label for label in labels):
            raise ValueError("proposal_labels must contain non-empty labels")
        object.__setattr__(self, "instruction", instruction)
        object.__setattr__(self, "capture_dir", Path(self.capture_dir).resolve())
        object.__setattr__(self, "output_dir", Path(self.output_dir).resolve())
        object.__setattr__(self, "proposal_labels", labels)


@dataclass
class PipelineResult:
    instruction: str
    status: PipelineStatus
    selected_object_id: Optional[str] = None
    selection_reason: str = ""
    mask_path: Optional[str] = None
    geometry_path: Optional[str] = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    contact_assessment: Optional[str] = None
    planning_status: PlanningStatus = PlanningStatus.NOT_REQUESTED
    operator_approved: bool = False
    physical_execution_blocked: bool = True
    stage_history: list[str] = field(default_factory=list)
    error: Optional[str] = None
    occluder_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["status"] = self.status.value
        value["planning_status"] = self.planning_status.value
        return value


CommandRunner = Callable[[Sequence[str], int], subprocess.CompletedProcess]


def _default_runner(command: Sequence[str], timeout_seconds: int):
    return subprocess.run(
        list(command),
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )


class OfflineVLMOrchestrator:
    """Coordinates only saved-data perception, geometry, and RViz preview."""

    def __init__(
        self,
        *,
        python: Path = DEFAULT_PYTHON,
        system_python: Path = DEFAULT_SYSTEM_PYTHON,
        dino_model: Path = DEFAULT_DINO_MODEL,
        sam_model: Path = DEFAULT_SAM_MODEL,
        qwen_model: Path = DEFAULT_QWEN_MODEL,
        yolo_world_model: Optional[Path] = None,
        runner: CommandRunner = _default_runner,
    ):
        # Do not resolve this symlink: virtual environments intentionally point
        # at the system interpreter while relying on their original argv[0]
        # path to activate the environment's site-packages.
        self.python = Path(python)
        self.system_python = Path(system_python)
        self.dino_model = Path(dino_model).resolve()
        self.sam_model = Path(sam_model).resolve()
        self.qwen_model = Path(qwen_model).resolve()
        self.yolo_world_model = (
            Path(yolo_world_model).resolve() if yolo_world_model else None
        )
        self.runner = runner

    @staticmethod
    def _validate_capture(capture_dir: Path) -> Path:
        if not capture_dir.is_dir():
            raise ValueError(f"capture directory does not exist: {capture_dir}")
        rgb = sorted(capture_dir.glob("*_rgb.png"))
        depth = sorted(capture_dir.glob("*_depth_mm.png"))
        metadata = sorted(capture_dir.glob("*_meta.json"))
        if len(rgb) < 1 or len(depth) < 12 or len(metadata) < 1:
            raise ValueError(
                "capture requires at least 1 RGB frame, 12 depth frames, and metadata"
            )
        return rgb[0]

    def _run(self, command: Sequence[str], timeout_seconds: int, stage: str):
        completed = self.runner(command, timeout_seconds)
        if completed.returncode != 0:
            stderr = (completed.stderr or "").strip()
            stdout = (completed.stdout or "").strip()
            detail = stderr or stdout or f"return code {completed.returncode}"
            raise RuntimeError(f"{stage} failed: {detail[-1200:]}")

    @staticmethod
    def _read_json(path: Path, label: str) -> dict[str, Any]:
        if not path.is_file():
            raise RuntimeError(f"{label} did not produce {path}")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid {label} JSON at {path}: {exc}") from exc
        if not isinstance(value, dict):
            raise RuntimeError(f"{label} JSON must contain an object")
        return value

    @staticmethod
    def _selection_result(selector_data: dict[str, Any]) -> dict[str, Any]:
        results = selector_data.get("results")
        if not isinstance(results, list) or len(results) != 1:
            raise RuntimeError("selector must return exactly one request result")
        item = results[0]
        if not item.get("valid") or not isinstance(item.get("parsed"), dict):
            raise RuntimeError("selector returned invalid structured output")
        return item["parsed"]

    @staticmethod
    def _artifact_path(value: Any, root: Path, label: str) -> Path:
        path = Path(str(value or "")).resolve()
        resolved_root = root.resolve()
        if not path.is_file() or resolved_root not in path.parents:
            raise RuntimeError(f"{label} is missing or outside {resolved_root}")
        return path

    @staticmethod
    def _contact_assessment(candidates: list[dict[str, Any]]) -> PipelineStatus:
        # A valid plane/normal supports a contact attempt.  Projected mask
        # clearance, even for the measured 20 mm cup, cannot prove a vacuum seal
        # or 3D clearance from loose neighbours.
        clearance = float(candidates[0]["mask_clearance_m"])
        if not math.isfinite(clearance) or clearance < 0.0:
            raise ValueError("geometry returned invalid projected mask clearance")
        return PipelineStatus.CONTACT_ATTEMPT

    def run(self, request: PipelineRequest) -> PipelineResult:
        result = PipelineResult(
            instruction=request.instruction,
            status=PipelineStatus.INTERNAL_ERROR,
            operator_approved=request.operator_approved,
        )
        request.output_dir.mkdir(parents=True, exist_ok=True)
        result_path = request.output_dir / "pipeline_result.json"
        try:
            rgb_path = self._validate_capture(request.capture_dir)
            result.stage_history.append("capture_validated")

            proposals_dir = request.output_dir / "proposals"
            proposal_command = [
                str(self.python), str(GROUNDING_SCRIPT),
                "--dino-model", str(self.dino_model),
                "--sam-model", str(self.sam_model),
                "--image", str(rgb_path),
                "--crop", request.crop,
                "--output", str(proposals_dir),
            ]
            for label in request.proposal_labels:
                proposal_command.extend(["--label", label])
            if self.yolo_world_model is not None:
                proposal_command.extend([
                    "--yolo-world-model", str(self.yolo_world_model),
                    "--yolo-label", request.proposal_labels[0],
                ])
            self._run(proposal_command, 180, "proposal generation")
            proposals = self._read_json(proposals_dir / "results.json", "proposals")
            detections = proposals.get("detections")
            if not isinstance(detections, list) or not detections:
                result.status = PipelineStatus.SELECTION_ERROR
                result.error = (
                    "No candidate regions were proposed; target absence is not proven."
                )
                result.stage_history.append("no_proposals")
                return self._finish(result, result_path)
            result.stage_history.append("proposals_ready")

            contact_sheet = self._artifact_path(
                proposals.get(
                    "candidate_masked_contact_sheet",
                    proposals.get("candidate_contact_sheet"),
                ),
                proposals_dir,
                "candidate contact sheet",
            )
            scene_crop = self._artifact_path(
                proposals.get("scene_crop"), proposals_dir, "scene crop"
            )

            selector_dir = request.output_dir / "selection"
            selector_command = [
                str(self.python), str(SELECTOR_SCRIPT),
                "--model", str(self.qwen_model),
                "--image", str(contact_sheet),
                "--scene-image", str(scene_crop),
                "--candidates", str(proposals_dir / "results.json"),
                "--output", str(selector_dir),
                "--request", request.instruction,
            ]
            if request.suggest_occluders:
                selector_command.append("--suggest-occluders")
            self._run(selector_command, 240, "candidate selection")
            selected = self._selection_result(
                self._read_json(selector_dir / "results.json", "selection")
            )
            result.selection_reason = str(selected.get("reason", ""))
            selection_status = selected.get("status")
            if selection_status == "absent":
                suggestions = selected.get("occluder_ids")
                if request.suggest_occluders and isinstance(suggestions, list):
                    valid_ids = {item["candidate_id"] for item in detections}
                    result.occluder_ids = list(dict.fromkeys(
                        item for item in suggestions
                        if isinstance(item, str) and item in valid_ids
                    ))
                result.status = PipelineStatus.TARGET_ABSENT
                result.stage_history.append("target_absent")
                return self._finish(result, result_path)
            if selection_status == "ambiguous":
                result.status = PipelineStatus.TARGET_AMBIGUOUS
                result.stage_history.append("target_ambiguous")
                return self._finish(result, result_path)
            if selection_status == "not_proposed":
                result.status = PipelineStatus.TARGET_NOT_PROPOSED
                result.stage_history.append("target_not_proposed")
                return self._finish(result, result_path)
            if selection_status != "selected":
                result.status = PipelineStatus.SELECTION_ERROR
                result.error = f"unknown selection status: {selection_status!r}"
                return self._finish(result, result_path)

            object_id = str(selected["object_id"])
            detection = next(
                (item for item in detections if item.get("candidate_id") == object_id),
                None,
            )
            if detection is None:
                result.status = PipelineStatus.SELECTION_ERROR
                result.error = f"selected object ID is not a proposal: {object_id}"
                return self._finish(result, result_path)
            try:
                mask_path = self._artifact_path(
                    detection.get("mask_path"), proposals_dir, "selected mask"
                )
            except RuntimeError as exc:
                result.status = PipelineStatus.MASK_INVALID
                result.error = str(exc)
                return self._finish(result, result_path)
            result.selected_object_id = object_id
            result.mask_path = str(mask_path)
            result.stage_history.append("target_selected")

            geometry_path = request.output_dir / "geometry.json"
            self._run([
                str(self.system_python), str(GEOMETRY_SCRIPT),
                "--capture-dir", str(request.capture_dir),
                "--mask", str(mask_path),
                "--object-id", object_id,
                "--crop", request.crop,
                "--output", str(geometry_path),
            ], 120, "mask geometry")
            geometry = self._read_json(geometry_path, "geometry")
            candidates = geometry.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                result.status = PipelineStatus.GEOMETRY_ERROR
                result.error = "geometry produced no candidates"
                return self._finish(result, result_path)
            result.geometry_path = str(geometry_path)
            result.candidates = candidates
            contact_status = self._contact_assessment(candidates)
            result.contact_assessment = contact_status.value
            result.status = contact_status
            result.stage_history.append("geometry_ready")

            if request.request_preview:
                try:
                    self._run([
                        str(self.system_python), str(PREVIEW_SCRIPT),
                        "--geometry", str(geometry_path),
                    ], 360, "RViz preview")
                    result.planning_status = PlanningStatus.PREVIEW_READY
                    result.status = PipelineStatus.PREVIEW_READY
                    result.stage_history.append("preview_ready")
                except RuntimeError as exc:
                    result.planning_status = PlanningStatus.FAILED
                    result.status = PipelineStatus.PLANNING_FAILED
                    result.error = str(exc)
                    result.stage_history.append("planning_failed")

            if request.operator_approved and result.status in {
                PipelineStatus.CONTACT_ATTEMPT,
                PipelineStatus.SEAL_LIKELY,
                PipelineStatus.PREVIEW_READY,
            }:
                result.status = PipelineStatus.PHYSICAL_EXECUTION_BLOCKED
                result.stage_history.append("operator_approval_recorded")
                result.stage_history.append("physical_execution_blocked")
            elif request.operator_approved:
                result.stage_history.append("operator_approval_not_actionable")
            return self._finish(result, result_path)
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            result.status = PipelineStatus.INTERNAL_ERROR
            result.error = str(exc)
            result.stage_history.append("internal_error")
            return self._finish(result, result_path)

    @staticmethod
    def _finish(result: PipelineResult, path: Path) -> PipelineResult:
        path.write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--capture-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proposal-label", action="append", required=True)
    parser.add_argument("--crop", default=DEFAULT_CROP)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--approve", action="store_true")
    args = parser.parse_args()
    request = PipelineRequest(
        instruction=args.instruction,
        capture_dir=args.capture_dir,
        output_dir=args.output,
        proposal_labels=tuple(args.proposal_label),
        crop=args.crop,
        request_preview=args.preview,
        operator_approved=args.approve,
    )
    result = OfflineVLMOrchestrator().run(request)
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.error is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
