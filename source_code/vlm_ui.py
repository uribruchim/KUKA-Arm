#!/usr/bin/env python3
"""Local Gradio UI for perception, RViz review and gated execution."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from uuid import uuid4

import gradio as gr

from vlm_ui_backend import (
    EXECUTION_CAPABILITY,
    SCENES,
    arm_physical_execution,
    capture_live,
    compute_geometry,
    execute_physical_once,
    replay_mock_preview,
    run_mock_preview,
    run_perception,
    selected_scene,
)

APP_MODE = os.environ.get("KUKA_APP_MODE", "demo").strip().lower()
if APP_MODE not in {"demo", "physical"}:
    raise RuntimeError("KUKA_APP_MODE must be demo or physical")

LOGGER = logging.getLogger(__name__)
MAX_CLEARING_PASSES = 3


def load_saved_scene(scene_name):
    try:
        capture = selected_scene(scene_name)
    except Exception:
        LOGGER.exception("Could not load saved scene")
        return None, {}, "Scene unavailable.", {}, "", None, ""
    return capture.rgb_path, {"capture_dir": capture.directory}, "Scene loaded.", {}, "", None, ""


def take_snapshot():
    try:
        capture = capture_live()
    except Exception:
        LOGGER.exception("Camera capture failed")
        return None, {}, "Camera error.", {}, "", None, ""
    return capture.rgb_path, {"capture_dir": capture.directory}, "Frame captured.", {}, "", None, ""


def detect(scene_state, instruction):
    if not scene_state.get("capture_dir"):
        return None, None, None, "", {}, "Capture a frame first.", "", None, "", ""
    try:
        result = run_perception(Path(scene_state["capture_dir"]), instruction)
    except Exception:
        LOGGER.exception("Object detection failed")
        return None, None, None, "", {}, "Detection failed.", "", None, "", ""
    candidates = {item["candidate_id"]: item for item in result.get("candidates", [])}
    selected = result["pipeline"].get("selected_object_id")
    status = result["pipeline"].get("status")
    message = {
        "target_absent": "Object not detected.",
        "target_ambiguous": "Ambiguous match.",
        "target_not_proposed": "No match.",
        "selection_error": "Selection failed.",
        "internal_error": "Detection failed.",
    }.get(status, "Object selected.")
    completed_passes = 0
    if scene_state.get("search_instruction") == result["instruction"]:
        completed_passes = scene_state.get("completed_passes", 0)
    result["completed_passes"] = completed_passes
    if status == "target_absent":
        occluders = result["occluder_ids"]
        if completed_passes >= MAX_CLEARING_PASSES:
            message = "Target not visible. Search limit reached."
        elif occluders:
            selected = occluders[0]
            result["selection_role"] = "occluder"
            message = f"Target not visible. Occluder selected ({completed_passes + 1}/{MAX_CLEARING_PASSES})."
        else:
            message = "Target not visible. No suitable occluder."
    candidate_id = selected if selected in candidates else ""
    selected_item = candidates.get(candidate_id)
    result["reviewed_candidate_id"] = candidate_id
    return (
        result.get("candidate_overlay"),
        result.get("candidate_sheet"),
        selected_item.get("isolated_crop_path") if selected_item else None,
        candidate_id,
        result,
        message,
        "",
        None,
        "",
        "",
    )


def geometry(state, candidate_id):
    state = dict(state)
    state.pop("geometry_path", None)
    state.pop("frozen_plan_path", None)
    state.pop("physical_authorization_path", None)
    if not candidate_id:
        return None, state, "Find an object first.", "", gr.skip(), ""
    is_occluder = state.get("selection_role") == "occluder"
    candidate_ids = state["occluder_ids"] if is_occluder else [candidate_id]
    for item_id in candidate_ids:
        try:
            result = compute_geometry(state, item_id)
        except Exception:
            LOGGER.exception("Contact geometry failed for %s", item_id)
            continue
        if not is_occluder or result["geometry_candidates"][0]["mask_clearance_m"] >= 0.010:
            break
    else:
        message = "No occluder fits the cup." if is_occluder else "Geometry failed."
        return None, state, message, "", gr.skip(), ""
    candidate = result["geometry_candidates"][0]
    clearance = 1000 * candidate["mask_clearance_m"]
    summary = f"Plane RMS {1000 * candidate['plane_rms_m']:.2f} mm · Cup clearance {clearance:.1f} mm"
    if clearance < 10:
        summary += " · Cup may not fit"
    selected_mask = next(
        item["isolated_crop_path"] for item in state["candidates"]
        if item["candidate_id"] == item_id
    )
    message = "Occluder contact ready." if is_occluder else "Contact point ready."
    return result["geometry_overlay"], result, message, summary, selected_mask, ""


def preview(state):
    state = dict(state)
    state.pop("frozen_plan_path", None)
    state.pop("physical_authorization_path", None)
    state.pop("preview_ticket", None)
    if not state.get("geometry_path"):
        yield state, "Set the contact point first.", ""
        return
    yield state, "Planning…", ""
    try:
        updated = run_mock_preview(state)
    except Exception as exc:
        LOGGER.exception("RViz preview failed")
        message = "RViz unavailable." if str(exc).startswith("RViz preview is blocked") else "Preview failed."
        yield state, message, ""
        return
    message = "Occluder preview complete." if updated.get("selection_role") == "occluder" else "RViz preview complete."
    ticket = uuid4().hex
    yield dict(updated, preview_ticket=ticket), message, ticket


def find_and_preview(scene_state, instruction, preview_target=False):
    detected = detect(scene_state, instruction)
    yield detected
    candidate_id, state = detected[3:5]
    if not candidate_id or (state.get("selection_role") != "occluder" and not preview_target):
        return

    unchanged = (gr.skip(),) * 2
    contact_image, state, status, summary, mask, _ = geometry(state, candidate_id)
    yield *unchanged, mask, gr.skip(), state, status, "", contact_image, summary, ""
    if state.get("geometry_path"):
        for state, status, ticket in preview(state):
            yield *unchanged, gr.skip(), gr.skip(), state, gr.skip(), status, gr.skip(), gr.skip(), ticket


def replay(state):
    if not state.get("frozen_plan_path"):
        return "Plan a path first."
    try:
        replay_mock_preview(state)
    except Exception:
        LOGGER.exception("RViz replay failed")
        return "Replay failed."
    return "Replay complete."


def approve(state, preview_ticket):
    if (
        not state.get("frozen_plan_path")
        or not preview_ticket
        or preview_ticket != state.get("preview_ticket")
    ):
        return state, "Review the current RViz path first.", gr.skip()
    try:
        updated = arm_physical_execution(state, True, "EXECUTE")
    except Exception as exc:
        LOGGER.exception("RViz approval failed")
        state = dict(state)
        state.pop("physical_authorization_path", None)
        if str(exc).startswith("Physical contact is locked"):
            return state, "Contact locked.", ""
        return state, "Approval failed.", ""
    ticket = uuid4().hex
    return dict(updated, approval_ticket=ticket), "Path approved.", ticket


def execution_update(state, message):
    skip = gr.skip()
    return (skip,) * 6 + (state, skip, message, skip, skip, skip)


def execute(state, approval_ticket):
    if (
        not state.get("physical_authorization_path")
        or not approval_ticket
        or approval_ticket != state.get("approval_ticket")
    ):
        yield execution_update(state, "Approve the RViz path first.")
        return
    updated = dict(state)
    updated.pop("physical_authorization_path", None)
    updated.pop("approval_ticket", None)
    yield execution_update(updated, "Running KUKA…")
    try:
        execute_physical_once(state)
    except Exception as exc:
        LOGGER.exception("Physical execution failed")
        detail = str(exc)
        message = "Run failed."
        if "Physical authorization expired" in detail:
            message = "Approval expired."
        elif "Robot moved after preview" in detail:
            message = "Robot position changed. Replan."
        elif "Connection refused" in detail:
            message = "KUKA motion connection refused."
        yield execution_update(updated, message)
        return
    if state.get("selection_role") != "occluder":
        yield execution_update(updated, "Back at HOME.")
        return

    # A completed pass requires a fresh scene and its own RViz approval.
    yield execution_update({}, "Back at HOME. Scanning again…")
    try:
        capture = capture_live()
    except Exception:
        LOGGER.exception("Could not recapture after the occluder pass")
        yield execution_update({}, "Camera error. Capture again.")
        return
    scene = {
        "capture_dir": capture.directory,
        "completed_passes": state.get("completed_passes", 0) + 1,
        "search_instruction": state["instruction"],
    }
    for update in find_and_preview(scene, state["instruction"], preview_target=True):
        yield capture.rgb_path, scene, *update


CSS = """
.run button { background: #b91c1c !important; color: white !important; }
.panel { border: 1px solid var(--border-color-primary); padding: 14px; }
"""

with gr.Blocks(title="KUKA", css=CSS) as demo:
    gr.Markdown("# KUKA")
    scene_state = gr.State({})
    pipeline_state = gr.State({})
    candidate = gr.State("")
    # Ordinary inputs capture the visible preview and approval at click time.
    preview_ticket = gr.Textbox(visible=False, interactive=False)

    with gr.Row():
        with gr.Column(elem_classes="panel"):
            scene = gr.Dropdown(list(SCENES), value="Arrangement 5 (mixed objects)", label="Scene", visible=False)
            load = gr.Button("Load scene", visible=False)
            capture = gr.Button("Capture")
            instruction = gr.Textbox(value="Find the orange ball.", label="Target")
            detect_button = gr.Button("Find", variant="primary")
            status = gr.Markdown()
        source_image = gr.Image(label="Camera", interactive=False)

    with gr.Column(elem_classes="panel"):
        with gr.Row():
            candidates_overlay = gr.Image(label="Detections", interactive=False)
            candidate_sheet = gr.Image(label="Masks", interactive=False)
            selected_mask = gr.Image(label="Selection", interactive=False)
        geometry_button = gr.Button("Set contact point")

    with gr.Row(elem_classes="panel"):
        geometry_image = gr.Image(label="Contact", interactive=False)
        geometry_summary = gr.Markdown()

    with gr.Column(elem_classes="panel"):
        with gr.Row():
            preview_button = gr.Button("Plan in RViz", variant="primary")
            replay_button = gr.Button("Replay")
            if APP_MODE == "physical":
                approval_ticket = gr.Textbox(visible=False, interactive=False)
                approve_button = gr.Button("Approve RViz path")
                execute_button = gr.Button("Run KUKA", elem_classes="run")
        motion_status = gr.Markdown()

    # Serialize actions that can replace, approve, or execute the current plan.
    queue = {"concurrency_id": "kuka_workflow"}
    scene_outputs = [
        source_image, scene_state, status, pipeline_state, motion_status,
        geometry_image, geometry_summary,
    ]
    load.click(load_saved_scene, [scene], scene_outputs, **queue)
    capture.click(take_snapshot, [], scene_outputs, **queue)
    detection_outputs = [
        candidates_overlay, candidate_sheet, selected_mask, candidate,
        pipeline_state, status, motion_status, geometry_image, geometry_summary, preview_ticket,
    ]
    detect_button.click(
        find_and_preview,
        [scene_state, instruction],
        detection_outputs,
        **queue,
    )
    geometry_button.click(
        geometry,
        [pipeline_state, candidate],
        [geometry_image, pipeline_state, status, geometry_summary, selected_mask, motion_status],
        **queue,
    )
    preview_button.click(preview, [pipeline_state], [pipeline_state, motion_status, preview_ticket], **queue)
    replay_button.click(replay, [pipeline_state], [motion_status], **queue)
    if APP_MODE == "physical":
        approve_button.click(
            approve, [pipeline_state, preview_ticket],
            [pipeline_state, motion_status, approval_ticket], **queue,
        )
        execute_button.click(
            execute, [pipeline_state, approval_ticket], [source_image, scene_state, *detection_outputs], **queue
        )


if __name__ == "__main__":
    assert EXECUTION_CAPABILITY == "explicit_double_approval"
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=False,
        allowed_paths=["/home/lab/vlm_artifacts"],
    )
