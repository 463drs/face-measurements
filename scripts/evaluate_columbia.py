"""Measure PD on the Columbia photos with gaze 0 (5 head poses per subject) -> data/processed/columbia_pd.csv.

Usage (from the project root, after scripts.prepare_columbia):
    python -m scripts.evaluate_columbia [--workers N]
"""
import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2

from facemeasure import build_detector, build_landmark_model, build_selector, load_config
from facemeasure.config import PROJECT_ROOT
from facemeasure.geometry import normalize_landmarks
from facemeasure.iris import IrisNotFoundError, refine_iris
from facemeasure.measurements import estimate_pd
from facemeasure.pipeline import pd_from_landmarks
from facemeasure.schemas import FACEMESH478_EYE_CONTOURS, FACEMESH478_NAMES, resolve_landmarks

MANIFEST = PROJECT_ROOT / "data" / "processed" / "columbia_manifest.csv"
OUT = PROJECT_ROOT / "data" / "processed" / "columbia_pd.csv"
CAMERA_DISTANCE_MM = 2000

COLUMNS = ["image_id", "subject", "head_pose_deg", "glasses", "included",
           "pd_camera_mm", "pd_network_mm", "pd_refined_mm", "reject_reason",
           "yaw_deg", "pitch_deg", "pd_mm", "pd_reject_reason"]


@cache
def pipeline():
    cfg = load_config("columbia_facemesh")
    return (cfg.data.paths[0], build_detector(cfg.detector), build_selector(cfg.target_selector),
            build_landmark_model(cfg.landmark_model))


def measure(photo: dict) -> dict:
    """`reject_reason` explains an empty `pd_refined_mm`, `pd_reject_reason` an empty `pd_mm`."""
    root, detector, select, landmark_model = pipeline()
    image = cv2.cvtColor(cv2.imread(str(root / photo["path"])), cv2.COLOR_BGR2RGB)
    landmarks = landmark_model(image, select(detector(image)).detection)
    points = resolve_landmarks(landmarks.points, FACEMESH478_NAMES)
    eye_contours = {side: landmarks.points[list(idx)] for side, idx in FACEMESH478_EYE_CONTOURS.items()}
    norm = normalize_landmarks(points)
    row = {name: photo[name] for name in COLUMNS[:5]}
    row["pd_camera_mm"] = round(norm.ipd_px * CAMERA_DISTANCE_MM / float(photo["focal_px"]), 3)
    row["pd_network_mm"] = round(estimate_pd(norm).pd_mm, 3)
    result = pd_from_landmarks(image, landmarks)
    row |= {
        "yaw_deg": round(result.pose.yaw, 2),
        "pitch_deg": round(result.pose.pitch, 2),
        "pd_mm": "" if result.pd_mm is None else round(result.pd_mm, 3),
        "pd_reject_reason": str(result.reject_reason or ""),
    }
    try:
        refined = estimate_pd(normalize_landmarks(refine_iris(image, points, eye_contours)))
        return row | {"pd_refined_mm": round(refined.pd_mm, 3), "reject_reason": ""}
    except IrisNotFoundError as e:
        return row | {"pd_refined_mm": "", "reject_reason": str(e)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    with MANIFEST.open(newline="") as f:
        photos = [r for r in csv.DictReader(f) if r["gaze_v_deg"] == r["gaze_h_deg"] == "0"]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(measure, photos))
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUT}, iris edge not found in {sum(r['pd_refined_mm'] == '' for r in rows)}")
    print(f"Pipeline: {dict(Counter(r['pd_reject_reason'] or 'measured' for r in rows))}")


if __name__ == "__main__":
    main()
