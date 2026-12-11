"""Known point layouts (schemas) and their sizes. Add an entry here when introducing a new layout.

Indices are 0-based. "Right"/"left" are always the subject's side, so on a frontal image the
subject's right side appears on the image's left.
"""
from collections.abc import Mapping

import numpy as np

SCHEMA_NUM_POINTS: dict[str, int] = {
    "yunet5": 5,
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
