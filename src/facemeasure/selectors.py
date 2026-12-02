"""Target selectors: pick the one detection to run the landmark model on.

In production a selector works from the detections alone (e.g. largest face). On test datasets
an image can contain several faces but only one is annotated, so evaluation uses GT-based
selectors that pick the detection matching the annotation, or report why they couldn't.

Selectors are plain functions; config params are bound with `functools.partial` (see `build_selector`).
"""
from typing import Protocol

import numpy as np

from .geometry import box_area, box_iou, points_to_box
from .structures import Detection, Selection, SelectionStatus


class TargetSelector(Protocol):
    def __call__(self, detections: list[Detection], *, gt_points: np.ndarray | None = None) -> Selection:
        """Pick the target among `detections` (may be empty).

        `gt_points`: (N, 2) annotated points of the target face, when available (test datasets).
        Selectors that need them raise if they are missing; others ignore them.
        """


def gt_match(
    detections: list[Detection], *, gt_points: np.ndarray | None = None, iou_threshold: float = 0.3
) -> Selection:
    """Picks the detection whose box has the highest IoU with the GT points' bounding box.

    The GT box is the min/max of the annotated points, so it is tighter than a detector box
    (e.g. ibug68 has no forehead points) and IoUs of correct matches are well below 1:
    keep `iou_threshold` moderate.
    """
    if gt_points is None:
        raise ValueError("gt_match requires gt_points")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in [0, 1], got {iou_threshold}")

    target_box = points_to_box(gt_points)
    if not detections:
        return Selection(SelectionStatus.NO_DETECTION, None, n_detections=0, target_box=target_box)

    ious = box_iou(np.stack([d.box for d in detections]), target_box)
    best = int(np.argmax(ious))  # ties -> earliest, i.e. highest score
    best_iou = float(ious[best])
    matched = best_iou >= iou_threshold
    return Selection(
        status=SelectionStatus.OK if matched else SelectionStatus.NO_MATCH,
        detection=detections[best] if matched else None,
        n_detections=len(detections),
        best_index=best,
        best_iou=best_iou,
        target_box=target_box,
    )


def largest_face(detections: list[Detection], *, gt_points: np.ndarray | None = None) -> Selection:
    """Picks the detection with the largest box area. `gt_points` is ignored."""
    if not detections:
        return Selection(SelectionStatus.NO_DETECTION, None, n_detections=0)

    best = int(np.argmax(box_area(np.stack([d.box for d in detections]))))  # ties -> earliest, i.e. highest score
    return Selection(SelectionStatus.OK, detections[best], n_detections=len(detections), best_index=best)
