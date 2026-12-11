#!/usr/bin/env python3
"""Generate local Grounding DINO boxes and SAM2 masks for a saved bin crop."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Sam2Model,
    Sam2Processor,
)


LABELS = [
    "an Iron Man LEGO figure",
    "a red rectangular block",
    "a Rubik's cube",
    "a yellow object",
    "a large blue rectangular block",
    "a green tape measure",
]
COLORS = [
    (255, 40, 40),
    (30, 220, 80),
    (40, 120, 255),
    (255, 180, 30),
    (220, 50, 220),
    (30, 220, 220),
    (120, 220, 40),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dino-model", type=Path, required=True)
    parser.add_argument("--sam-model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crop", default=None)
    parser.add_argument(
        "--label",
        action="append",
        dest="labels",
        help="Repeat to override the default Grounding DINO proposal labels.",
    )
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--yolo-world-model", type=Path)
    parser.add_argument("--yolo-label")
    parser.add_argument(
        "--max-box-area-ratio",
        type=float,
        default=0.85,
        help="Reject non-instance proposals covering most of the bin crop.",
    )
    parser.add_argument(
        "--max-mask-area-ratio",
        type=float,
        default=0.22,
        help="Reject masks too broad to represent one bin object.",
    )
    args = parser.parse_args()
    labels = [label.strip() for label in (args.labels or LABELS) if label.strip()]
    if not labels:
        raise ValueError("At least one non-empty proposal label is required.")
    if not 0.0 < args.max_box_area_ratio <= 1.0:
        raise ValueError("--max-box-area-ratio must be in (0, 1].")
    if not 0.0 < args.max_mask_area_ratio <= 1.0:
        raise ValueError("--max-mask-area-ratio must be in (0, 1].")
    args.output.mkdir(parents=True, exist_ok=True)
    image = Image.open(args.image).convert("RGB")
    if args.crop:
        crop_xyxy = tuple(int(value) for value in args.crop.split(","))
        if len(crop_xyxy) != 4:
            raise ValueError("--crop must contain x1,y1,x2,y2")
        image = image.crop(crop_xyxy)
    scene_crop_path = args.output / "scene_crop.png"
    image.save(scene_crop_path)
    process = psutil.Process()

    torch.cuda.reset_peak_memory_stats()
    dino_load_start = time.perf_counter()
    dino_processor = AutoProcessor.from_pretrained(args.dino_model, local_files_only=True)
    dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
        args.dino_model,
        local_files_only=True,
        torch_dtype=torch.float32,
    ).to("cuda")
    dino_load_seconds = time.perf_counter() - dino_load_start
    crop_area = float(image.width * image.height)
    # Grounding DINO expects one caption per image.  A nested list of phrases is
    # rejected by current fast tokenizers; sentence-separated phrases preserve
    # the open-vocabulary prompt while keeping the image/text batch aligned.
    caption = ". ".join(label.rstrip(" .") for label in labels) + "."
    inputs = dino_processor(images=image, text=[caption], return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = dino_model(**inputs)
    torch.cuda.synchronize()
    dino_latency = time.perf_counter() - started
    processed = dino_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=args.threshold,
        text_threshold=args.text_threshold,
        target_sizes=[(image.height, image.width)],
    )[0]
    text_labels = processed.get("text_labels", processed.get("labels", []))
    detections = []
    for box, score, model_label in zip(
        processed["boxes"], processed["scores"], text_labels
    ):
        values = [float(value) for value in box.tolist()]
        width = max(0.0, values[2] - values[0])
        height = max(0.0, values[3] - values[1])
        box_area_ratio = width * height / crop_area
        if box_area_ratio > args.max_box_area_ratio:
            continue
        detections.append({
            "box_xyxy": values,
            "score": float(score.item()),
            "label": str(model_label),
            "box_area_ratio": box_area_ratio,
        })
    del outputs, inputs, dino_model, dino_processor
    gc.collect()
    torch.cuda.empty_cache()

    # Optional complementary open-vocabulary localizer.  It is used only as an
    # additional source of boxes; SAM and the VLM still independently segment
    # and review the resulting candidates.  This addresses detector blind spots
    # without trusting YOLO labels as ground truth.
    yolo_latency = None
    if args.yolo_world_model is not None and args.yolo_label:
        from ultralytics import YOLOWorld

        yolo = YOLOWorld(str(args.yolo_world_model))
        yolo.set_classes([args.yolo_label])
        started = time.perf_counter()
        yolo_result = yolo.predict(
            source=np.asarray(image),
            conf=0.05,
            iou=0.45,
            device=0,
            verbose=False,
        )[0]
        torch.cuda.synchronize()
        yolo_latency = time.perf_counter() - started
        if yolo_result.boxes is not None:
            for box, score in zip(
                yolo_result.boxes.xyxy.cpu().tolist(),
                yolo_result.boxes.conf.cpu().tolist(),
            ):
                width = max(0.0, float(box[2]) - float(box[0]))
                height = max(0.0, float(box[3]) - float(box[1]))
                ratio = width * height / crop_area
                if ratio <= args.max_box_area_ratio:
                    detections.append({
                        "box_xyxy": [float(v) for v in box],
                        "score": float(score),
                        "label": f"yolo-open-vocabulary:{args.yolo_label}",
                        "box_area_ratio": ratio,
                    })
        del yolo, yolo_result
        gc.collect()
        torch.cuda.empty_cache()

    sam_load_start = time.perf_counter()
    sam_processor = Sam2Processor.from_pretrained(args.sam_model, local_files_only=True)
    sam_model = Sam2Model.from_pretrained(
        args.sam_model,
        local_files_only=True,
        torch_dtype=torch.float32,
    ).to("cuda")
    sam_load_seconds = time.perf_counter() - sam_load_start
    sam_total_latency = 0.0
    masks = []
    for index, detection in enumerate(detections):
        sam_inputs = sam_processor(
            images=image,
            input_boxes=[[detection["box_xyxy"]]],
            return_tensors="pt",
        ).to("cuda")
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            sam_outputs = sam_model(**sam_inputs, multimask_output=False)
        torch.cuda.synchronize()
        sam_total_latency += time.perf_counter() - started
        post = sam_processor.post_process_masks(
            sam_outputs.pred_masks.cpu(), sam_inputs["original_sizes"]
        )[0]
        mask = post.squeeze().numpy().astype(bool)
        mask_path = args.output / f"mask_{index:02d}.png"
        Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(mask_path)
        detection["candidate_id"] = f"obj_{index:02d}"
        detection["mask_path"] = str(mask_path)
        detection["mask_area_px"] = int(mask.sum())
        detection["mask_area_ratio"] = float(mask.sum()) / crop_area
        masks.append(mask)

    # Deduplicate only near-identical masks.  Containment alone is not enough:
    # one real object may sit in front of another (for example a ball touching a
    # figure), and dropping the smaller mask would merge two valid instances.
    keep = [
        detection["mask_area_ratio"] <= args.max_mask_area_ratio
        for detection in detections
    ]
    for left in range(len(masks)):
        if not keep[left]:
            continue
        for right in range(left + 1, len(masks)):
            if not keep[right]:
                continue
            intersection = int(np.logical_and(masks[left], masks[right]).sum())
            union = int(np.logical_or(masks[left], masks[right]).sum())
            if union and intersection / union >= 0.85:
                if int(masks[left].sum()) >= int(masks[right].sum()):
                    keep[right] = False
                else:
                    keep[left] = False
                    break
    detections = [item for item, retain in zip(detections, keep) if retain]
    masks = [mask for mask, retain in zip(masks, keep) if retain]
    for index, detection in enumerate(detections):
        detection["candidate_id"] = f"obj_{index:02d}"

    overlay = image.convert("RGBA")
    overlay_pixels = np.array(overlay)
    for index, mask in enumerate(masks):
        color = COLORS[index % len(COLORS)]
        overlay_pixels[mask, :3] = (
            0.55 * overlay_pixels[mask, :3] + 0.45 * np.asarray(color)
        ).astype(np.uint8)
    overlay = Image.fromarray(overlay_pixels, mode="RGBA").convert("RGB")
    draw = ImageDraw.Draw(overlay)
    for index, detection in enumerate(detections):
        color = COLORS[index % len(COLORS)]
        box = [int(round(value)) for value in detection["box_xyxy"]]
        draw.rectangle(box, outline=color, width=3)
        caption = f"{detection['candidate_id']} {detection['label']} {detection['score']:.2f}"
        draw.rectangle((box[0], max(0, box[1] - 16), min(image.width, box[0] + 205), box[1]), fill="black")
        draw.text((box[0] + 2, max(0, box[1] - 14)), caption, fill="white")
    overlay_path = args.output / "candidates_overlay.png"
    overlay.save(overlay_path)

    # A label-neutral view is the input for the VLM selector.  Detector class
    # names are deliberately omitted: they are proposals, not ground truth,
    # and must not bias the closed-set candidate choice.
    # Keep the original pixels visible.  Filled masks obscured small semantic
    # details (notably Iron Man's face); boxes and IDs are sufficient here.
    id_overlay = image.copy()
    id_draw = ImageDraw.Draw(id_overlay)
    for index, detection in enumerate(detections):
        color = COLORS[index % len(COLORS)]
        box = [int(round(value)) for value in detection["box_xyxy"]]
        id_draw.rectangle(box, outline=color, width=3)
        caption = detection["candidate_id"]
        id_draw.rectangle(
            (box[0], max(0, box[1] - 16), min(image.width, box[0] + 48), box[1]),
            fill="black",
        )
        id_draw.text((box[0] + 2, max(0, box[1] - 14)), caption, fill="white")
    id_overlay_path = args.output / "candidate_ids_overlay.png"
    id_overlay.save(id_overlay_path)

    # A contact sheet makes small/overlapping candidates legible to the VLM.
    tile_size = 180
    columns = 4
    rows = max(1, (len(detections) + columns - 1) // columns)
    contact_sheet = Image.new("RGB", (columns * tile_size, rows * tile_size), "white")
    sheet_draw = ImageDraw.Draw(contact_sheet)
    for index, detection in enumerate(detections):
        box = [int(round(value)) for value in detection["box_xyxy"]]
        pad = 6
        crop_box = (
            max(0, box[0] - pad),
            max(0, box[1] - pad),
            min(image.width, box[2] + pad),
            min(image.height, box[3] + pad),
        )
        crop = image.crop(crop_box)
        crop.thumbnail((tile_size - 12, tile_size - 34), Image.Resampling.LANCZOS)
        x0 = (index % columns) * tile_size
        y0 = (index // columns) * tile_size
        x = x0 + (tile_size - crop.width) // 2
        y = y0 + 28 + (tile_size - 28 - crop.height) // 2
        contact_sheet.paste(crop, (x, y))
        sheet_draw.rectangle((x0, y0, x0 + tile_size - 1, y0 + tile_size - 1), outline="black", width=2)
        sheet_draw.text((x0 + 6, y0 + 6), detection["candidate_id"], fill="black")
    contact_sheet_path = args.output / "candidate_contact_sheet.png"
    contact_sheet.save(contact_sheet_path)

    # A second sheet isolates the SAM instance pixels on a neutral background.
    # This prevents a semantic selector from naming a neighbouring object that
    # happens to share the detector box while preserving the object's texture.
    masked_sheet = Image.new("RGB", (columns * tile_size, rows * tile_size), "white")
    masked_draw = ImageDraw.Draw(masked_sheet)
    image_pixels = np.asarray(image)
    for index, (detection, mask) in enumerate(zip(detections, masks)):
        box = [int(round(value)) for value in detection["box_xyxy"]]
        pad = 6
        left = max(0, box[0] - pad)
        top = max(0, box[1] - pad)
        right = min(image.width, box[2] + pad)
        bottom = min(image.height, box[3] + pad)
        crop_pixels = np.array(image_pixels[top:bottom, left:right], copy=True)
        crop_mask = mask[top:bottom, left:right]
        crop_pixels[~crop_mask] = 245
        crop = Image.fromarray(crop_pixels, mode="RGB")
        isolated_crop_path = args.output / f"{detection['candidate_id']}_isolated.png"
        crop.save(isolated_crop_path)
        detection["isolated_crop_path"] = str(isolated_crop_path)
        crop.thumbnail((tile_size - 12, tile_size - 34), Image.Resampling.LANCZOS)
        x0 = (index % columns) * tile_size
        y0 = (index // columns) * tile_size
        x = x0 + (tile_size - crop.width) // 2
        y = y0 + 28 + (tile_size - 28 - crop.height) // 2
        masked_sheet.paste(crop, (x, y))
        masked_draw.rectangle(
            (x0, y0, x0 + tile_size - 1, y0 + tile_size - 1),
            outline="black",
            width=2,
        )
        masked_draw.text((x0 + 6, y0 + 6), detection["candidate_id"], fill="black")
    masked_contact_sheet_path = args.output / "candidate_masked_contact_sheet.png"
    masked_sheet.save(masked_contact_sheet_path)

    summary = {
        "image": str(args.image),
        "dino_model": str(args.dino_model),
        "sam_model": str(args.sam_model),
        "labels": labels,
        "threshold": args.threshold,
        "text_threshold": args.text_threshold,
        "dino_load_seconds": dino_load_seconds,
        "dino_latency_seconds": dino_latency,
        "sam_load_seconds": sam_load_seconds,
        "sam_total_latency_seconds": sam_total_latency,
        "yolo_world_latency_seconds": yolo_latency,
        "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "rss_bytes": int(process.memory_info().rss),
        "overlay": str(overlay_path),
        "candidate_ids_overlay": str(id_overlay_path),
        "candidate_contact_sheet": str(contact_sheet_path),
        "candidate_masked_contact_sheet": str(masked_contact_sheet_path),
        "scene_crop": str(scene_crop_path),
        "detections": detections,
    }
    (args.output / "results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
