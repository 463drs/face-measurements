"""Known point layouts (schemas) and their sizes. Add an entry here when introducing a new layout.

Indices are 0-based. "Right"/"left" are always the subject's side (as in iBUG), so on a frontal
image the subject's right side appears on the image's left.
"""
from collections.abc import Mapping

import numpy as np

SCHEMA_NUM_POINTS: dict[str, int] = {
    "ibug68": 68,
    "yunet5": 5,
}


# ibug68 index layout (0-based) -> (contour index ranges, closed contour?).
# "Right"/"left" are the subject's: the right eye (36-41) is usually on the image's left.
IBUG68_REGIONS: dict[str, tuple[list[range], bool]] = {
    "jaw":   ([range(0, 17)], False),
    "brows": ([range(17, 22), range(22, 27)], False),           # right, left
    "nose":  ([range(27, 31), range(31, 36)], False),           # bridge, nostrils
    "eyes":  ([range(36, 42), range(42, 48)], True),            # right, left
    "mouth": ([range(48, 60), range(60, 68)], True),            # outer, inner lip
}


# Named ibug68 points for measurements
IBUG68_LANDMARKS: dict[str, int | tuple[int, ...]] = {
    # Eyes. ibug68 has no pupils; the eye-contour centers are the pupil proxy.
    "eye_r_outer": 36,
    "eye_r_upper_outer": 37,
    "eye_r_upper_inner": 38,
    "eye_r_inner": 39,
    "eye_r_lower_inner": 40,
    "eye_r_lower_outer": 41,
    "eye_l_inner": 42,
    "eye_l_upper_inner": 43,
    "eye_l_upper_outer": 44,
    "eye_l_outer": 45,
    "eye_l_lower_outer": 46,
    "eye_l_lower_inner": 47,
    "eye_r_center": tuple(range(36, 42)),
    "eye_l_center": tuple(range(42, 48)),
    "eyes_midpoint": tuple(range(36, 48)),
    # Brows.
    "brow_r_outer": 17,
    "brow_r_mid": 19,
    "brow_r_inner": 21,
    "brow_l_inner": 22,
    "brow_l_mid": 24,
    "brow_l_outer": 26,
    # Nose. 31/35 are the lower nostril edges, not the widest points of the alae.
    "nose_bridge_top": 27,
    "nose_tip": 30,
    "subnasale": 33,
    "nostril_r": 31,
    "nostril_l": 35,
    # Mouth, outer contour.
    "mouth_corner_r": 48,
    "cupid_peak_r": 50,
    "upper_lip_top": 51,
    "cupid_peak_l": 52,
    "mouth_corner_l": 54,
    "lower_lip_bottom": 57,
    # Mouth, inner contour.
    "mouth_inner_corner_r": 60,
    "upper_lip_inner": 62,
    "mouth_inner_corner_l": 64,
    "lower_lip_inner": 66,
    # Jaw: approximate. Contour points slide along the visible silhouette (with pose too) and are
    # not anatomically fixed.
    "jaw_r_top": 0,
    "jaw_r_angle": 4,
    "chin": 8,
    "jaw_l_angle": 12,
    "jaw_l_top": 16,
}


def num_points(schema: str) -> int:
    """Number of points in `schema`; raises KeyError for an unknown schema."""
    try:
        return SCHEMA_NUM_POINTS[schema]
    except KeyError:
        raise KeyError(f"unknown point schema {schema!r}; known: {sorted(SCHEMA_NUM_POINTS)}") from None


def resolve_landmarks(points: np.ndarray, names: Mapping[str, int | tuple[int, ...]]) -> dict[str, np.ndarray]:
    """Name -> (K,) coordinates for each entry of `names` (e.g. `IBUG68_LANDMARKS`), from (N, K) `points`.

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
