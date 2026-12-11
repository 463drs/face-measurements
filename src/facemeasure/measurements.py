"""Face measurements from normalized landmarks (see `geometry.normalize_landmarks`).

All lengths are in IPD units: the distance between the two eye-contour centers (ibug68 has no
pupils), not the anatomical interpupillary distance. Multiply by `NormalizedLandmarks.ipd_px`
for pixels. "Right"/"left" are the subject's.

Note: eye width and inner canthal distance are coupled to the IPD unit itself (each eye center
lies roughly midway between its corners, so IPD ~ ICD + mean eye width). Do not treat them as
independent features; an "eye spacing" feature would be the ratio ICD / eye width.
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .structures import NormalizedLandmarks


@dataclass(frozen=True)
class Measurement:
    """One named measurement over named landmarks."""

    name: str
    points: tuple[str, ...]
    """Landmark names `fn` needs, e.g. from `schemas.IBUG68_LANDMARKS`."""
    fn: Callable[..., float]
    """Called with the (2,) normalized coordinates of `points`, positionally and in that order."""


def dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


MEASUREMENTS: tuple[Measurement, ...] = (
    Measurement("mouth_width", ("mouth_corner_r", "mouth_corner_l"), dist),
    # Approximate: ibug68 has no alar points; 31/35 are the lower nostril edges, so this
    # underestimates the true alar width.
    Measurement("nose_width", ("nostril_r", "nostril_l"), dist),
    Measurement("eye_r_width", ("eye_r_outer", "eye_r_inner"), dist),
    Measurement("eye_l_width", ("eye_l_inner", "eye_l_outer"), dist),
    Measurement("inner_canthal_distance", ("eye_r_inner", "eye_l_inner"), dist),
)


def measure(
    norm: NormalizedLandmarks, measurements: Sequence[Measurement] = MEASUREMENTS
) -> dict[str, float]:
    """Name -> value for each measurement; NaN if any point it needs is missing from `norm.points`."""
    out = {}
    for m in measurements:
        if m.name in out:
            raise ValueError(f"duplicate measurement name {m.name!r}")
        if all(p in norm.points for p in m.points):
            out[m.name] = float(m.fn(*(norm.points[p] for p in m.points)))
        else:
            out[m.name] = float("nan")
    return out
