"""Known point layouts (schemas) and their sizes. Add an entry here when introducing a new layout.

Indices are 0-based. "Right"/"left" are always the subject's side, so on a frontal image the
subject's right side appears on the image's left.
"""
from collections.abc import Mapping

import numpy as np

SCHEMA_NUM_POINTS: dict[str, int] = {
    "yunet5": 5,
    "facemesh478": 478,
}

FACEMESH478_NAMES: dict[str, int] = {
    "pupil_r": 468,
    "pupil_l": 473,
    # The top and bottom iris points (470, 472, 475, 477) are left out: eyelids usually hide them.
    "iris_nasal_r": 469,
    "iris_temporal_r": 471,
    "iris_nasal_l": 476,
    "iris_temporal_l": 474,
    "eye_inner_r": 133,
    "eye_outer_r": 33,
    "eye_inner_l": 362,
    "eye_outer_l": 263,
    "eyelid_upper_r": 159,
    "eyelid_lower_r": 145,
    "eyelid_upper_l": 386,
    "eyelid_lower_l": 374,
    "nose_bridge": 168,
    "nose_tip": 1,
    "mouth_corner_r": 61,
    "mouth_corner_l": 291,
    "chin": 152,
    "forehead": 10,
}

# Closed outline of the visible eye: outer corner, upper lid, inner corner, lower lid.
FACEMESH478_EYE_CONTOURS: dict[str, tuple[int, ...]] = {
    "r": (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
    "l": (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249),
}


def num_points(schema: str) -> int:
    """Number of points in `schema`; raises KeyError for an unknown schema."""
    try:
        return SCHEMA_NUM_POINTS[schema]
    except KeyError:
        raise KeyError(f"unknown point schema {schema!r}; known: {sorted(SCHEMA_NUM_POINTS)}") from None


def resolve_landmarks(points: np.ndarray, names: Mapping[str, int | tuple[int, ...]]) -> dict[str, np.ndarray]:
    """Name -> (K,) coordinates for each entry of `names`, from (N, K) `points`.

    Tuple entries are the mean of their points. Works for any schema: `points` must just be
    ordered as `names` expects. Results are copies; float input keeps its dtype.
    """
    if points.ndim != 2:
        raise ValueError(f"points must be (N, K), got shape {points.shape}")
    n = len(points)
    out = {}
    for name, idx in names.items():
        flat = idx if isinstance(idx, tuple) else (idx,)
        if not flat or not all(0 <= i < n for i in flat):
            raise IndexError(f"landmark {name!r}: indices {idx} out of range for {n} points")
        out[name] = points[list(flat)].mean(axis=0)
    return out
