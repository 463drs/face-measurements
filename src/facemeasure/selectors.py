"""Target selectors: pick the one detection to run the landmark model on.

A selector works from the detections alone (e.g. largest face).

Selectors are plain functions; config params are bound with `functools.partial` (see `build_selector`).
"""
from typing import Protocol

import numpy as np

from .geometry import box_area
from .structures import Detection, Selection, SelectionStatus


class TargetSelector(Protocol):
    def __call__(self, detections: list[Detection]) -> Selection:
        """Pick the target among `detections` (may be empty)."""


def largest_face(detections: list[Detection]) -> Selection:
    """Picks the detection with the largest box area."""
    if not detections:
        return Selection(SelectionStatus.NO_DETECTION, None, n_detections=0)

    best = int(np.argmax(box_area(np.stack([d.box for d in detections]))))  # ties -> earliest, i.e. highest score
    return Selection(SelectionStatus.OK, detections[best], n_detections=len(detections), best_index=best)
