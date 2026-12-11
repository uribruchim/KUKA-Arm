#!/usr/bin/env python3
"""Safe backend for the supervised local VLM demonstration UI.

Physical execution is delegated to a separate one-shot process only after an
RViz-previewed plan is frozen and the operator completes both approval gates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
import subprocess
import uuid
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw
from safety_limits import PICK_A6_MAX_DELTA_DEG, PICK_POLE_CLEARANCE_M

from vlm_orchestrator import (
    DEFAULT_CROP,
    GEOMETRY_SCRIPT,
    DEFAULT_YOLO_WORLD_MODEL,
    OfflineVLMOrchestrator,
    PipelineRequest,
)


ARTIFACT_ROOT = Path("/home/lab/vlm_artifacts/ui_runs")
CAPTURE_SCRIPT = Path("/home/lab/vlm_artifacts/capture_d415_snapshot.py")
PREVIEW_SCRIPT = Path("/home/lab/vlm_geometry_to_rviz.py")
PHYSICAL_SCRIPT = Path("/home/lab/vlm_execute_frozen_plan.py")
SYSTEM_PYTHON = Path("/usr/bin/python3")
EXECUTION_CAPABILITY = "explicit_double_approval"

R_BASE_FROM_CAMERA = np.array([
    [0.02382172, -0.99952360, 0.01962392],
    [-0.99934296, -0.02434459, -0.02685131],
    [0.02731625, -0.01897138, -0.99944680],
])
T_BASE_FROM_CAMERA = np.array([-0.35560609, -0.10648696, 1.02772653])

SCENES = {
    "Arrangement 1": Path("/home/lab/vlm_artifacts/captures/arrangement1_20261008"),
    "Arrangement 2 (occlusion)": Path("/home/lab/vlm_artifacts/captures/arrangement2_20261008"),
    "Arrangement 4 (ball + gear)": Path("/home/lab/vlm_artifacts/captures/arrangement4_20261008"),
    "Arrangement 5 (mixed objects)": Path("/home/lab/vlm_artifacts/captures/arrangement5_20261008"),
    "Arrangement 6 (no Iron Man)": Path("/home/lab/vlm_artifacts/captures/arrangement6_20261008"),
}

BASE_PROPOSAL_LABELS = (
    "a toy figure",
    "a tape measure",
    "pliers",
    "a wrench",
    "a cube",
    "a ball",
    "a gear",
    "a distinct object",
)


Runner = Callable[[Sequence[str], int], subprocess.CompletedProcess]


def _run(command: Sequence[str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(item) for item in command],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _paired_stem(path: Path, suffix: str) -> str:
    if not path.name.endswith(suffix):
        raise ValueError(f"Unexpected capture filename: {path.name}")
    return path.name[: -len(suffix)]


@dataclass(frozen=True)
class CaptureSet:
    directory: str
    rgb_path: str
    frame_stems: tuple[str, ...]
    width: int
    height: int
    rgb_sha256: str


def validate_capture_set(capture_dir: Path) -> CaptureSet:
    """Validate 12 readable RGB/depth/meta triplets with consistent dimensions."""
    capture_dir = Path(capture_dir).resolve()
    if not capture_dir.is_dir():
        raise ValueError(f"Capture directory does not exist: {capture_dir}")
    rgb = {_paired_stem(p, "_rgb.png"): p for p in capture_dir.glob("*_rgb.png")}
    depth = {
        _paired_stem(p, "_depth_mm.png"): p
        for p in capture_dir.glob("*_depth_mm.png")
    }
    meta = {_paired_stem(p, "_meta.json"): p for p in capture_dir.glob("*_meta.json")}
    common = sorted(set(rgb) & set(depth) & set(meta))
    if len(common) < 12:
        raise ValueError(
            f"Need 12 paired RGB/depth/meta frames; found {len(common)} in {capture_dir}"
        )
    common = common[:12]
    expected_size = None
    for stem in common:
        with Image.open(rgb[stem]) as image:
            image.load()
            rgb_size = image.size
        with Image.open(depth[stem]) as image:
            image.load()
            depth_size = image.size
        metadata = json.loads(meta[stem].read_text(encoding="utf-8"))
        meta_size = (int(metadata["width"]), int(metadata["height"]))
        if rgb_size != depth_size or rgb_size != meta_size:
            raise ValueError(f"Frame dimensions disagree for {stem}")
        if expected_size is None:
            expected_size = rgb_size
        elif rgb_size != expected_size:
            raise ValueError("Capture dimensions change within one set")
        rgb_ref = Path(str(metadata.get("rgb_path", ""))).name
        depth_ref = Path(str(metadata.get("depth_mm_path", ""))).name
        if rgb_ref and rgb_ref != rgb[stem].name:
            raise ValueError(f"Metadata RGB reference mismatch for {stem}")
        if depth_ref and depth_ref != depth[stem].name:
            raise ValueError(f"Metadata depth reference mismatch for {stem}")
    first_rgb = rgb[common[0]]
    return CaptureSet(
        directory=str(capture_dir),
        rgb_path=str(first_rgb),
        frame_stems=tuple(common),
        width=int(expected_size[0]),
        height=int(expected_size[1]),
        rgb_sha256=_sha256(first_rgb),
    )


def new_run_dir(prefix: str = "run") -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    run_dir = ARTIFACT_ROOT / f"{prefix}_{stamp}_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def selected_scene(scene_name: str) -> CaptureSet:
    if scene_name not in SCENES:
        raise ValueError(f"Unknown saved scene: {scene_name!r}")
    return validate_capture_set(SCENES[scene_name])


def capture_live(runner: Runner = _run) -> CaptureSet:
    run_dir = new_run_dir("capture")
    capture_dir = run_dir / "capture"
    completed = runner(
        [SYSTEM_PYTHON, CAPTURE_SCRIPT, "--output", capture_dir, "--count", "12"],
        45,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "capture failed").strip()
        raise RuntimeError(detail[-1600:])
    return validate_capture_set(capture_dir)


def _english_request(instruction: str) -> str:
    instruction = str(instruction).strip()
    if not instruction:
        raise ValueError("Enter an object request in English.")
    if any("\u0590" <= char <= "\u05ff" for char in instruction):
        raise ValueError(
            "Hebrew translation is not enabled in this validated build. "
            "Please enter the request in English."
        )
    return instruction


def _target_label(instruction: str) -> str:
    """Remove command syntax, not vocabulary; works for arbitrary English nouns."""
    value = instruction.strip().rstrip(" .!?\t\n")
    value = re.sub(
        r"^(?:please\s+)?(?:find|locate|identify|select|extract|pick\s+up|get)\s+",
        "",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"^(?:the|a|an)\s+", "", value, flags=re.IGNORECASE)
    return value or instruction


def _rank_occluders(candidates: list[dict[str, Any]]) -> list[str]:
    masks = {}
    for item in candidates:
        with Image.open(item["mask_path"]) as image:
            masks[item["candidate_id"]] = np.asarray(image.convert("L")) > 0
    areas = {key: int(np.count_nonzero(mask)) for key, mask in masks.items()}
    ranked = []
    for item in candidates:
        key = item["candidate_id"]
        area = areas[key]
        if not area:
            continue
        mask = masks[key]
        # An area made up of two separate contained proposals is likely a merged mask.
        parts = [
            other for other_key, other in masks.items()
            if other.shape == mask.shape and 0.2 * area <= areas[other_key] <= 0.8 * area
            and np.count_nonzero(mask & other) >= 0.9 * areas[other_key]
        ]
        if any(
            np.count_nonzero(first & second) <= 0.1 * area
            and np.count_nonzero(mask & (first | second)) >= 0.65 * area
            for first, second in combinations(parts, 2)
        ):
            continue
        ranked.append((-area, -item["score"], key))
    return [key for _, _, key in sorted(ranked)]


def run_perception(
    capture_dir: Path,
    instruction: str,
    *,
    orchestrator_factory=OfflineVLMOrchestrator,
) -> dict[str, Any]:
    capture = validate_capture_set(capture_dir)
    instruction = _english_request(instruction)
    run_dir = new_run_dir("detect")
    # The request itself is a localization prompt.  The remaining prompts are
    # generic proposal families, never object-specific correction rules.
    labels = tuple(dict.fromkeys((_target_label(instruction),) + BASE_PROPOSAL_LABELS))
    request = PipelineRequest(
        instruction=instruction,
        capture_dir=Path(capture.directory),
        output_dir=run_dir,
        proposal_labels=labels,
        crop=DEFAULT_CROP,
        suggest_occluders=True,
    )
    try:
        orchestrator = orchestrator_factory(yolo_world_model=DEFAULT_YOLO_WORLD_MODEL)
    except TypeError:
        # Test doubles and alternate factories may expose the original no-arg API.
        orchestrator = orchestrator_factory()
    result = orchestrator.run(request)
    proposals_path = run_dir / "proposals" / "results.json"
    proposals = {}
    if proposals_path.is_file():
        proposals = json.loads(proposals_path.read_text(encoding="utf-8"))
    candidates = []
    for item in proposals.get("detections", []):
        candidate_id = str(item.get("candidate_id", ""))
        if not re.fullmatch(r"obj_\d{2,}", candidate_id):
            continue
        mask = Path(str(item.get("mask_path", ""))).resolve()
        root = (run_dir / "proposals").resolve()
        if not mask.is_file() or root not in mask.parents:
            continue
        candidates.append({
            "candidate_id": candidate_id,
            "mask_path": str(mask),
            "isolated_crop_path": str((mask.parent / f"{candidate_id}_isolated.png").resolve()),
            "score": float(item.get("score", 0.0)),
            "detector_hint": str(item.get("label", "")),
        })
    pipeline = result.to_dict()
    payload = {
        "execution_capability": EXECUTION_CAPABILITY,
        "run_dir": str(run_dir),
        "capture": asdict(capture),
        "instruction": instruction,
        "pipeline": pipeline,
        "candidates": candidates,
        "occluder_ids": _rank_occluders(candidates) if pipeline["status"] == "target_absent" else [],
        "candidate_sheet": proposals.get("candidate_masked_contact_sheet"),
        "candidate_overlay": proposals.get("candidate_ids_overlay"),
    }
    (run_dir / "ui_state.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def _candidate(state: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    for item in state.get("candidates", []):
        if item.get("candidate_id") == candidate_id:
            return item
    raise ValueError(f"Candidate {candidate_id!r} is not part of this run")


def compute_geometry(
    state: dict[str, Any], candidate_id: str, runner: Runner = _run
) -> dict[str, Any]:
    if state.get("execution_capability") != EXECUTION_CAPABILITY:
        raise RuntimeError("Invalid UI state: execution boundary is missing")
    item = _candidate(state, candidate_id)
    run_dir = Path(state["run_dir"]).resolve()
    if ARTIFACT_ROOT.resolve() not in run_dir.parents:
        raise RuntimeError("Run directory is outside the UI artifact root")
    geometry_path = run_dir / f"geometry_{candidate_id}.json"
    completed = runner([
        SYSTEM_PYTHON,
        GEOMETRY_SCRIPT,
        "--capture-dir", state["capture"]["directory"],
        "--mask", item["mask_path"],
        "--object-id", candidate_id,
        "--crop", DEFAULT_CROP,
        "--output", geometry_path,
    ], 120)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "geometry failed").strip()
        raise RuntimeError(detail[-1600:])
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    candidates = geometry.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise RuntimeError("No reliable plane/normal candidate was produced")
    required = (
        "surface_point_base", "normal_base", "approach_point_base",
        "plane_rms_m", "inlier_ratio", "normal_p90_deviation_deg",
        "mask_clearance_m",
    )
    for candidate in candidates:
        for key in required:
            value = candidate.get(key)
            values = value if isinstance(value, list) else [value]
            if not values or any(not math.isfinite(float(v)) for v in values):
                raise RuntimeError(f"Geometry candidate contains invalid {key}")
    overlay = _geometry_overlay(state, item, candidates[0], run_dir)
    state = dict(state)
    state["reviewed_candidate_id"] = candidate_id
    state["geometry_path"] = str(geometry_path)
    state["geometry_candidates"] = candidates
    state["geometry_overlay"] = str(overlay)
    state["contact_assessment"] = (
        "20 mm cup footprint fits the projected mask"
        if float(candidates[0]["mask_clearance_m"]) >= 0.010
        else "normal is usable; suction footprint may not fully fit"
    )
    return state


def _geometry_overlay(
    state: dict[str, Any], item: dict[str, Any], candidate: dict[str, Any], run_dir: Path
) -> Path:
    scene = Image.open(state["capture"]["rgb_path"]).convert("RGB")
    x1, y1, x2, y2 = [int(v) for v in DEFAULT_CROP.split(",")]
    crop = scene.crop((x1, y1, x2, y2)).convert("RGBA")
    mask = Image.open(item["mask_path"]).convert("L")
    if mask.size != crop.size:
        raise RuntimeError("Mask and crop dimensions disagree")
    tint = Image.new("RGBA", crop.size, (0, 210, 255, 105))
    crop.alpha_composite(Image.composite(tint, Image.new("RGBA", crop.size), mask))
    draw = ImageDraw.Draw(crop)
    u, v = [int(value) for value in candidate["pixel_uv"]]
    local_u, local_v = u - x1, v - y1
    metadata_path = sorted(Path(state["capture"]["directory"]).glob("*_meta.json"))[0]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    fx, fy = float(metadata["fx"]), float(metadata["fy"])
    ppx, ppy = float(metadata["ppx"]), float(metadata["ppy"])
    surface_base = np.asarray(candidate["surface_point_base"], dtype=float)
    normal_base = np.asarray(candidate["normal_base"], dtype=float)
    surface_camera = R_BASE_FROM_CAMERA.T @ (surface_base - T_BASE_FROM_CAMERA)
    normal_camera = R_BASE_FROM_CAMERA.T @ normal_base

    def project(point_camera):
        return np.array([
            fx * point_camera[0] / point_camera[2] + ppx - x1,
            fy * point_camera[1] / point_camera[2] + ppy - y1,
        ])

    start = project(surface_camera)
    end = project(surface_camera + 0.080 * normal_camera)
    direction = end - start
    if float(np.linalg.norm(direction)) < 16.0:
        direction = np.array([0.0, -22.0])
        normal_label = "N (mostly out of image)"
    else:
        normal_label = "SURFACE NORMAL"
    end = start + direction

    # Project a 20 mm square patch in the fitted plane and a 20 mm cup footprint.
    reference = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(reference, normal_camera))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    axis_a = np.cross(normal_camera, reference)
    axis_a /= np.linalg.norm(axis_a)
    axis_b = np.cross(normal_camera, axis_a)
    corners = []
    for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        corners.append(tuple(project(surface_camera + 0.018 * (sa * axis_a + sb * axis_b))))
    draw.polygon(corners, fill=(0, 210, 255, 55), outline=(0, 255, 255, 255))
    draw.text((corners[0][0], corners[0][1] - 14), "FITTED PLANE", fill=(0, 255, 255, 255))
    cup_radius_px = max(5.0, 0.010 * (fx + fy) * 0.5 / surface_camera[2])
    draw.ellipse(
        (local_u - cup_radius_px, local_v - cup_radius_px,
         local_u + cup_radius_px, local_v + cup_radius_px),
        outline=(255, 215, 0, 255), width=3,
    )
    draw.ellipse((local_u - 4, local_v - 4, local_u + 4, local_v + 4), fill=(255, 40, 40, 255))
    draw.line((start[0], start[1], end[0], end[1]), fill=(255, 40, 40, 255), width=4)
    draw.polygon([
        (end[0], end[1]),
        (end[0] - 7, end[1] + 10),
        (end[0] + 7, end[1] + 10),
    ], fill=(255, 40, 40, 255))
    draw.text((end[0] + 5, end[1] - 14), normal_label, fill=(255, 40, 40, 255))
    draw.text((local_u + cup_radius_px + 4, local_v), "20 mm CUP", fill=(255, 215, 0, 255))
    output = run_dir / f"geometry_{item['candidate_id']}_overlay.png"
    crop.convert("RGB").save(output)
    return output


def record_decision(state: dict[str, Any], decision: str) -> str:
    if decision not in {"approved_for_mock_preview", "rejected"}:
        raise ValueError("Unknown review decision")
    run_dir = Path(state["run_dir"]).resolve()
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "instruction": state.get("instruction"),
        "candidate_id": state.get("reviewed_candidate_id"),
        "geometry_path": state.get("geometry_path"),
        "execution_capability": EXECUTION_CAPABILITY,
    }
    target = run_dir / "operator_decision.json"
    temporary = run_dir / ".operator_decision.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(target)
    return str(target)


def mock_controller_ready(runner: Runner = _run) -> tuple[bool, str]:
    try:
        completed = runner(
            ["bash", "-lc", "source /opt/ros/humble/setup.bash && source /home/lab/kuka_model_ws/install/setup.bash && ros2 control list_hardware_components"],
            20,
        )
    except subprocess.TimeoutExpired:
        return False, "controller_manager did not answer within 20 seconds; start the ROS mock/controller stack"
    text = f"{completed.stdout}\n{completed.stderr}"
    ready = completed.returncode == 0 and (
        "kuka_mock_hardware_interface" in text or "mock_generic_system" in text
    )
    return ready, text.strip()[-1200:]


def run_mock_preview(state: dict[str, Any], runner: Runner = _run) -> dict[str, Any]:
    geometry = Path(str(state.get("geometry_path", ""))).resolve()
    if not geometry.is_file():
        raise ValueError("Compute and review geometry before preview")
    ready, detail = mock_controller_ready(runner)
    if not ready:
        raise RuntimeError(
            "RViz preview is blocked until the ROS fake-hardware stack is active. "
            f"Controller check: {detail or 'no controller response'}"
        )
    run_dir = Path(state["run_dir"])
    plan_path = run_dir / "frozen_previewed_plan.json"
    plan_path.unlink(missing_ok=True)
    completed = runner([
        SYSTEM_PYTHON, PREVIEW_SCRIPT,
        "--geometry", geometry,
        "--plan-output", plan_path,
    ], 360)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "preview failed").strip()
        raise RuntimeError(detail[-2000:])
    if not plan_path.is_file():
        raise RuntimeError("Preview completed without a frozen plan artifact")
    updated = dict(state)
    updated["frozen_plan_path"] = str(plan_path)
    updated.pop("physical_authorization_path", None)
    return updated


def replay_mock_preview(state: dict[str, Any], runner: Runner = _run) -> str:
    plan = Path(str(state.get("frozen_plan_path", "")))
    if not plan.is_file():
        raise ValueError("Plan and preview a trajectory first")
    ready, detail = mock_controller_ready(runner)
    if not ready:
        raise RuntimeError(f"Fake-hardware controller is not ready: {detail}")
    completed = runner([SYSTEM_PYTHON, PREVIEW_SCRIPT, "--frozen-plan", plan], 180)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "replay failed").strip()
        raise RuntimeError(detail[-2000:])
    return "Exact frozen trajectory replayed in RViz."


def arm_physical_execution(
    state: dict[str, Any], reviewed_rviz: bool, confirmation: str
) -> dict[str, Any]:
    plan = Path(str(state.get("frozen_plan_path", ""))).resolve()
    if not plan.is_file():
        raise ValueError("A successful RViz preview is required first")
    if reviewed_rviz is not True or confirmation.strip() != "EXECUTE":
        raise ValueError("Check the RViz review box and type EXECUTE exactly")
    plan_payload = json.loads(plan.read_text(encoding="utf-8"))
    if plan_payload.get("schema") == "kuka_vlm_frozen_plan_v2":
        spec = plan_payload.get("contact_validation", {}).get("spec", {})
        if spec.get("physical_contact_enabled") is not True:
            raise ValueError(
                "Physical contact is locked until calibration and compression limits are verified"
            )
        route_validation = plan_payload.get("route_validation", {})
        if (
            route_validation.get("pole_separation_m") != PICK_POLE_CLEARANCE_M
            or route_validation.get("a6_max_delta_deg") != PICK_A6_MAX_DELTA_DEG
        ):
            raise ValueError("Replan in RViz with the current right-side and pole clearance rules.")
    authorization = Path(state["run_dir"]) / "physical_authorization.json"
    payload = {
        "decision": "execute_physical_once",
        "issued_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": _sha256(plan),
        "candidate_id": state.get("reviewed_candidate_id"),
    }
    temporary = authorization.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(authorization)
    updated = dict(state)
    updated["physical_authorization_path"] = str(authorization)
    return updated


def execute_physical_once(state: dict[str, Any], runner: Runner = _run) -> str:
    plan = Path(str(state.get("frozen_plan_path", ""))).resolve()
    authorization = Path(str(state.get("physical_authorization_path", ""))).resolve()
    if not plan.is_file() or not authorization.is_file():
        raise ValueError("Physical execution is not armed")
    result_path = Path(state["run_dir"]) / "physical_execution_result.json"
    completed = runner([
        SYSTEM_PYTHON, PHYSICAL_SCRIPT,
        "--plan", plan,
        "--authorization", authorization,
        "--result", result_path,
    ], 900)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "physical execution failed").strip()
        raise RuntimeError(detail[-2400:])
    return "Physical HOME → approach → HOME sequence completed and HOME was verified."
