"""Pupillary distance in millimetres, with the metric scale taken from the iris diameter."""
from dataclasses import dataclass

import numpy as np

from .structures import NormalizedLandmarks

IRIS_DIAMETER_MM = 11.7  # adult mean of the horizontal visible diameter


@dataclass(frozen=True)
class PupillaryDistance:
    """PD at the gaze distance of the photo: eye convergence is not corrected."""

    pd_mm: float
    pd_r_mm: float
    """Nose bridge to the subject's right pupil, along the pupil line. `pd_r_mm + pd_l_mm == pd_mm`."""
    pd_l_mm: float
    iris_r_px: float
    iris_l_px: float
    mm_per_px: float


def estimate_pd(norm: NormalizedLandmarks, iris_diameter_mm: float = IRIS_DIAMETER_MM) -> PupillaryDistance:
    """`norm` must be normalised by the pupils and contain the iris edge points and `nose_bridge`."""
    p = norm.points
    iris_r_px = float(np.linalg.norm(p["iris_nasal_r"] - p["iris_temporal_r"])) * norm.ipd_px
    iris_l_px = float(np.linalg.norm(p["iris_nasal_l"] - p["iris_temporal_l"])) * norm.ipd_px
    iris_px = (iris_r_px + iris_l_px) / 2
    if iris_px < 1.0:
        raise ValueError(f"degenerate iris points, mean diameter {iris_px:.3f}px")

    mm_per_px = iris_diameter_mm / iris_px
    pd_mm = norm.ipd_px * mm_per_px
    bridge_x = float(p["nose_bridge"][0])  # pupils are at x = -0.5 (right) and 0.5 (left)
    return PupillaryDistance(
        pd_mm=pd_mm,
        pd_r_mm=(bridge_x + 0.5) * pd_mm,
        pd_l_mm=(0.5 - bridge_x) * pd_mm,
        iris_r_px=iris_r_px,
        iris_l_px=iris_l_px,
        mm_per_px=mm_per_px,
    )
