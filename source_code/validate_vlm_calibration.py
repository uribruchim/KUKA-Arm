#!/usr/bin/env python3
"""Fit and holdout-check camera-to-base calibration from measured correspondences."""

import argparse
import json
from pathlib import Path

import numpy as np


def fit_rigid(camera, base):
    camera = np.asarray(camera, dtype=float)
    base = np.asarray(base, dtype=float)
    if camera.shape != base.shape or camera.ndim != 2 or camera.shape[1] != 3:
        raise ValueError("camera/base points must be matching Nx3 arrays")
    if len(camera) < 3 or not np.all(np.isfinite(camera)) or not np.all(np.isfinite(base)):
        raise ValueError("at least three finite point pairs are required")
    c0, b0 = camera.mean(axis=0), base.mean(axis=0)
    u, _, vt = np.linalg.svd((camera - c0).T @ (base - b0))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    translation = b0 - rotation @ c0
    return rotation, translation


def errors(rotation, translation, camera, base):
    predicted = (rotation @ np.asarray(camera, dtype=float).T).T + translation
    return np.linalg.norm(predicted - np.asarray(base, dtype=float), axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.measurements.read_text(encoding="utf-8"))
    if payload.get("schema") != "kuka_camera_base_correspondences_v1":
        raise ValueError("unsupported calibration measurement schema")
    rows = payload["points"]
    fit_rows = [row for row in rows if row.get("set", "fit") == "fit"]
    holdout_rows = [row for row in rows if row.get("set") == "holdout"]
    rotation, translation = fit_rigid(
        [row["camera_m"] for row in fit_rows],
        [row["base_m"] for row in fit_rows],
    )
    report = {
        "schema": "kuka_camera_base_calibration_report_v1",
        "source": str(args.measurements.resolve()),
        "camera_serial": payload.get("camera_serial"),
        "rotation_base_from_camera": rotation.tolist(),
        "translation_base_from_camera_m": translation.tolist(),
        "det_rotation": float(np.linalg.det(rotation)),
    }
    for name, selected in (("fit", fit_rows), ("holdout", holdout_rows)):
        if not selected:
            continue
        values = errors(
            rotation, translation,
            [row["camera_m"] for row in selected],
            [row["base_m"] for row in selected],
        )
        report[name] = {
            "count": len(selected),
            "mean_error_mm": float(1000 * values.mean()),
            "rms_error_mm": float(1000 * np.sqrt(np.mean(values ** 2))),
            "max_error_mm": float(1000 * values.max()),
        }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
