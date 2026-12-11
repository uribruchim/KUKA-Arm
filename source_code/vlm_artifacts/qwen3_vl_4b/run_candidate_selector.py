#!/usr/bin/env python3
"""Choose only from existing candidate IDs with a local Qwen3-VL model."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


PROMPT = """You are a closed-set object selector for a robot perception test.
The last image shows candidate regions labelled obj_00, obj_01, and so on.
When two images are provided, the first image is the complete bin scene and the last
image is the candidate contact sheet.
Detector proposal hints are supplied below. They are weak evidence, not ground truth:
{proposal_hints}
Use a hint only when the isolated candidate's visible shape is compatible with it.
Reject a hint when the candidate visibly contradicts the target.
Target request: {request}
The UI currently sends English requests. Interpret the request literally and do not
apply object-specific exception rules.

Return exactly one compact JSON object and no markdown:
{{"status":"selected|absent|ambiguous|not_proposed","object_id":"obj_NN" or null,"reason":"brief visual reason"}}
Select only an ID visibly matching the request. Use ambiguous if more than one candidate
plausibly matches as different physical instances. Proposal generators may show a whole
object and one or more overlapping fragments of that same instance; in that case select
the most complete, best-isolated view rather than reporting ambiguity. Ambiguous requires
at least two distinct physical instances; otherwise its object_id must be null. If exactly
one instance visibly matches, use selected even when the depiction is stylized. Never
select an ID that your reason says does not match.
When a complete scene image is provided, use absent only if the target is not visible in
that complete scene. Use not_proposed if the target is visible in the complete scene but
none of the candidate IDs isolates it. Never invent an ID.
"""

OCCLUDER_PROMPT = """The first image shows the bin. The second shows segmented
candidates labeled with IDs. The requested target ({request}) is not visible.
Shortlist candidates worth checking for removal to reveal more of the bin.
Choose single, exposed pieces that cover a substantial patch and appear to have
some accessible flat surface. Ignore merged masks, fragments, and tangled or
interlocking objects. A piece can qualify even if only part of its top is flat.
The system will check actual cup clearance separately. You cannot see underneath,
so use plausible coverage rather than requiring evidence of the hidden target.
Return one JSON object with an occluder_ids array of IDs from this list: {ids}.
Example: {{"occluder_ids":["obj_03","obj_08"]}}. Use [] if nothing plausibly qualifies.
"""


SCENE_RECHECK_PROMPT = """Inspect only the visible contents of the bin.
Requested target: {request}
A candidate was rejected by a separate image check. Decide from this full scene.
Return only JSON: {{"visibility":"visible|not_visible|uncertain","reason":"brief visual reason"}}.
Use visible only if identifiable features of the requested object are actually
visible, even if partly covered. Use uncertain if there is a plausible but
inconclusive visible match. If no visible object shows the requested features,
use not_visible. Do not guess what is beneath other objects.
"""


def answer_visual_question(images, prompt, model, processor):
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt})
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    trimmed = output[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0]


def suggest_occluders(scene_image, candidate_sheet, request, valid_ids, model, processor):
    prompt = OCCLUDER_PROMPT.format(request=request, ids=", ".join(sorted(valid_ids)))
    raw = answer_visual_question([scene_image, candidate_sheet], prompt, model, processor)
    parsed = parse_json(raw)
    ids = parsed.get("occluder_ids") if isinstance(parsed, dict) else None
    if not isinstance(ids, list):
        return [], raw
    return list(dict.fromkeys(
        item for item in ids if isinstance(item, str) and item in valid_ids
    )), raw


def parse_json(text):
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def validate(parsed, valid_ids):
    if not isinstance(parsed, dict):
        return False
    status = parsed.get("status")
    object_id = parsed.get("object_id")
    if status == "selected":
        return object_id in valid_ids
    return status in {"absent", "ambiguous", "not_proposed"} and object_id is None


def verify_isolated_candidates(candidate_data, request, model, processor):
    """Generic binary check over isolated masks; contains no object-specific rules."""
    decisions = []
    matches = []
    for item in candidate_data["detections"]:
        path_value = item.get("isolated_crop_path")
        path = Path(path_value) if path_value else None
        if path is None or not path.is_file():
            return None, []
        candidate_image = Image.open(path).convert("RGB")
        prompt = f"""This image contains one isolated segmented object on a neutral background.
Target: {request}
Weak detector hint: {item.get('label', 'unknown')} with score {float(item.get('score', 0.0)):.2f}.
The hint may be wrong. Decide from the visible isolated object.
Return only compact JSON: {{"match":true|false,"confidence":"high|medium|low","reason":"brief"}}"""
        messages = [{"role": "user", "content": [
            {"type": "image", "image": candidate_image},
            {"type": "text", "text": prompt},
        ]}]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            output_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, output_ids)]
        raw = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        parsed = parse_json(raw)
        valid = (
            isinstance(parsed, dict)
            and isinstance(parsed.get("match"), bool)
            and parsed.get("confidence") in {"high", "medium", "low"}
        )
        decision = {
            "object_id": item["candidate_id"],
            "raw": raw,
            "parsed": parsed,
            "valid": valid,
        }
        decisions.append(decision)
        if valid and parsed["match"] and parsed["confidence"] in {"high", "medium"}:
            matches.append(item["candidate_id"])
    if len(matches) == 1:
        return {
            "status": "selected",
            "object_id": matches[0],
            "reason": "Exactly one isolated candidate passed binary visual verification.",
        }, decisions
    if len(matches) > 1:
        return {
            "status": "ambiguous",
            "object_id": None,
            "reason": f"Multiple isolated candidates matched: {matches}.",
        }, decisions
    return {
        "status": "ambiguous",
        "object_id": None,
        "reason": "No isolated candidate passed verification; manual review is required.",
    }, decisions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--scene-image", type=Path)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suggest-occluders", action="store_true")
    parser.add_argument(
        "--request",
        action="append",
        dest="requests",
        help="Repeat to select one or more requests; defaults to the legacy test set.",
    )
    args = parser.parse_args()

    candidate_data = json.loads(args.candidates.read_text(encoding="utf-8"))
    valid_ids = {item["candidate_id"] for item in candidate_data["detections"]}
    proposal_hints = "; ".join(
        f"{item['candidate_id']}: {item.get('label', 'unknown')} "
        f"(score {float(item.get('score', 0.0)):.2f})"
        for item in candidate_data["detections"]
    )
    image = Image.open(args.image).convert("RGB")
    scene_image = (
        Image.open(args.scene_image).convert("RGB") if args.scene_image else None
    )
    args.output.mkdir(parents=True, exist_ok=True)

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    default_requests = [
        "Find Iron Man.",
        "Find the large blue rectangular block.",
        "Find the Rubik's cube.",
        "Find the yellow object.",
        "מצא את איירון מן.",
        "Find the green tape measure.",
        "מצא את המטר הירוק.",
    ]
    requests = args.requests or default_requests
    results = []
    for request in requests:
        selector_request = request.strip()
        if not selector_request:
            raise ValueError("request must not be empty")
        content = []
        if scene_image is not None:
            content.append({"type": "image", "image": scene_image})
        content.extend([
            {"type": "image", "image": image},
            {"type": "text", "text": PROMPT.format(
                request=selector_request,
                proposal_hints=proposal_hints,
            )},
        ])
        messages = [{"role": "user", "content": content}]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        torch.cuda.synchronize()
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, output_ids)]
        raw = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        parsed = parse_json(raw)
        schema_retry = False
        if not validate(parsed, valid_ids):
            schema_retry = True
            messages.extend([
                {"role": "assistant", "content": [{"type": "text", "text": raw}]},
                {"role": "user", "content": [{"type": "text", "text": (
                    "The JSON violates the required schema. ambiguous/absent/"
                    "not_proposed must use object_id null. If your own visual reason "
                    "identifies exactly one matching candidate, return selected with "
                    "that valid ID. Return only one corrected JSON object."
                )}]},
            ])
            retry_inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            with torch.inference_mode():
                retry_ids = model.generate(
                    **retry_inputs, max_new_tokens=96, do_sample=False
                )
            retry_trimmed = [
                out[len(inp):]
                for inp, out in zip(retry_inputs.input_ids, retry_ids)
            ]
            raw = processor.batch_decode(
                retry_trimmed, skip_special_tokens=True
            )[0].strip()
            parsed = parse_json(raw)
        fallback_used = False
        fallback_decisions = []
        scene_recheck_raw = None
        # Confirm every positive sheet selection against that isolated SAM mask.
        if (
            validate(parsed, valid_ids)
            and parsed.get("status") == "selected"
        ):
            selected_id = parsed["object_id"]
            selected_item = next(
                item for item in candidate_data["detections"]
                if item["candidate_id"] == selected_id
            )
            selected_data = {"detections": [selected_item]}
            confirmation, confirmation_decisions = verify_isolated_candidates(
                selected_data, selector_request, model, processor
            )
            confirmed = (
                confirmation is not None
                and confirmation.get("status") == "selected"
                and confirmation.get("object_id") == selected_id
            )
            fallback_decisions.extend(confirmation_decisions)
            if not confirmed:
                parsed = {
                    "status": "ambiguous",
                    "object_id": None,
                    "reason": "The selected candidate failed isolated verification.",
                }
                raw = json.dumps(parsed, ensure_ascii=False)
                if args.suggest_occluders and scene_image is not None:
                    scene_recheck_raw = answer_visual_question(
                        [scene_image], SCENE_RECHECK_PROMPT.format(request=selector_request),
                        model, processor,
                    )
                    recheck = parse_json(scene_recheck_raw)
                    if (
                        isinstance(recheck, dict)
                        and recheck.get("visibility") == "not_visible"
                        and isinstance(recheck.get("reason"), str)
                        and recheck["reason"].strip()
                    ):
                        parsed = {
                            "status": "absent",
                            "object_id": None,
                            "reason": recheck["reason"].strip(),
                        }
        occluder_raw = None
        if (
            args.suggest_occluders and scene_image is not None
            and validate(parsed, valid_ids) and parsed["status"] == "absent"
        ):
            parsed["occluder_ids"], occluder_raw = suggest_occluders(
                scene_image, image, selector_request, valid_ids, model, processor
            )
        result = {
            "request": request,
            "selector_request": selector_request,
            "normalization_method": "english_direct",
            "canonical_object": None,
            "raw": raw,
            "parsed": parsed,
            "valid": validate(parsed, valid_ids),
            "schema_retry": schema_retry,
            "isolated_fallback_used": fallback_used,
            "isolated_fallback_decisions": fallback_decisions,
            "scene_recheck_raw": scene_recheck_raw,
            "occluder_raw": occluder_raw,
            "latency_seconds": time.perf_counter() - started,
        }
        results.append(result)
        print(json.dumps(result, ensure_ascii=False))

    summary = {"valid_ids": sorted(valid_ids), "results": results}
    (args.output / "results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
