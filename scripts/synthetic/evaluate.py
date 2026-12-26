"""Measure PD on a synthetic series and compare it with the truth -> data/processed/synthetic_SERIES.csv.

Usage (from the project root, after scripts.synthetic.generate):
    python -m scripts.synthetic.evaluate clean [--workers N]
    python -m scripts.synthetic.evaluate mixed --renders    # before noise, blur and JPEG -> synthetic_mixed_renders.csv
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np

from facemeasure import build_detector, build_landmark_model, build_selector, estimate_pose, load_config
from facemeasure.config import PROJECT_ROOT
from facemeasure.iris import IrisNotFoundError, fit_iris
from facemeasure.measurements import IRIS_DIAMETER_MM
from facemeasure.pipeline import pd_from_landmarks
from facemeasure.schemas import FACEMESH478_EYE_CONTOURS, FACEMESH478_NAMES, resolve_landmarks

from .generate import image_path, read_truth, render_path

COLUMNS = [
    "image_id", "pd_true_mm", "pd_network_mm", "pd_mm", "pd_fitted_mm", "reject_reason", "detail",
    # Relative errors of the parts, in pixels of the photo: 0.01 is 1% too large.
    "network_iris_error", "network_pupils_error", "fitted_iris_error", "fitted_pupils_error",
    "yaw_deg", "pitch_deg", "roll_deg",
    *(f"network_pupil_{side}_{axis}_px" for side in "rl" for axis in "xy"),
    *(f"fitted_{side}_{name}_px" for side in "rl" for name in ("x", "y", "diameter")),
]


@cache
def components():
    cfg = load_config("columbia_facemesh")
    return build_detector(cfg.detector), build_selector(cfg.target_selector), build_landmark_model(cfg.landmark_model)


def measure(truth: dict, before_degrade: bool = False) -> dict:
    """`pd_mm` is the pipeline result. `pd_network_mm` takes the pupils and the iris size from the network,
    `pd_fitted_mm` takes both from the circles fitted on the photo."""
    detector, select, landmark_model = components()
    path = render_path(truth) if before_degrade else image_path(truth)
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    row = dict.fromkeys(COLUMNS, "") | {"image_id": truth["image_id"], "pd_true_mm": truth["pd_mm"]}
    face = select(detector(image)).detection
    if face is None:
        return row | {"reject_reason": "no_face"}
    landmarks = landmark_model(image, face)
    points = resolve_landmarks(landmarks.points, FACEMESH478_NAMES)
    pose, result = estimate_pose(landmarks), pd_from_landmarks(image, landmarks)
    row |= {
        "pd_mm": "" if result.pd_mm is None else result.pd_mm,
        "reject_reason": str(result.reject_reason or ""), "detail": result.detail,
        "yaw_deg": pose.yaw, "pitch_deg": pose.pitch, "roll_deg": pose.roll,
    }

    true_iris = np.mean([truth[f"iris_{s}_diameter_px"] for s in "rl"])
    true_pd = np.hypot(*(truth[f"iris_l_{a}_px"] - truth[f"iris_r_{a}_px"] for a in "xy"))

    def errors(name: str, pd_px: float, iris_px: float) -> dict:
        return {f"pd_{name}_mm": pd_px / iris_px * IRIS_DIAMETER_MM / np.cos(np.radians(pose.yaw)),
                f"{name}_iris_error": iris_px / true_iris - 1, f"{name}_pupils_error": pd_px / true_pd - 1}

    row |= errors("network", np.linalg.norm(points["pupil_l"] - points["pupil_r"]),
                  np.mean([np.linalg.norm(points[f"iris_nasal_{s}"] - points[f"iris_temporal_{s}"]) for s in "rl"]))
    row |= {f"network_pupil_{s}_{a}_px": float(points[f"pupil_{s}"][i]) for s in "rl" for i, a in enumerate("xy")}
    try:
        fits = {s: fit_iris(image, points[f"iris_nasal_{s}"], points[f"iris_temporal_{s}"],
                            landmarks.points[list(FACEMESH478_EYE_CONTOURS[s])]) for s in "rl"}
    except IrisNotFoundError:
        return row
    for side, fit in fits.items():
        row |= dict(zip((f"fitted_{side}_{n}_px" for n in ("x", "y", "diameter")), (*fit.center, fit.diameter_px)))
    return row | errors("fitted", np.linalg.norm(fits["l"].center - fits["r"].center),
                        np.mean([f.diameter_px for f in fits.values()]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("series")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--renders", action="store_true", help="use the images before noise, blur and JPEG")
    args = parser.parse_args()

    faces = read_truth(args.series)
    if not faces:
        raise SystemExit(f"no truth.csv for series {args.series!r}")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(measure, faces, [args.renders] * len(faces)))
    out = PROJECT_ROOT / "data" / "processed" / f"synthetic_{args.series}{'_renders' if args.renders else ''}.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}, rejected {sum(r['reject_reason'] != '' for r in rows)}")
    for name in ("pd_network_mm", "pd_mm", "pd_fitted_mm"):
        e = np.array([r[name] - r["pd_true_mm"] for r in rows if r[name] != ""])
        if len(e) == 0:
            continue
        print(f"{name:14} n={len(e)} mean {e.mean():+.2f}, "
              f"mean abs {np.abs(e).mean():.2f}, max abs {np.abs(e).max():.2f} mm")


if __name__ == "__main__":
    main()
