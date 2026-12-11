import numpy as np
import pytest

from facemeasure.schemas import resolve_landmarks


def test_resolve_any_point_dim_and_schema():
    pts = np.arange(15, dtype=np.float64).reshape(5, 3)
    out = resolve_landmarks(pts, {"a": 4, "b": (0, 2)})
    np.testing.assert_array_equal(out["a"], pts[4])
    np.testing.assert_allclose(out["b"], (pts[0] + pts[2]) / 2)


def test_resolve_rejects_out_of_range():
    with pytest.raises(IndexError, match="'x'"):
        resolve_landmarks(np.zeros((5, 2)), {"x": 5})
    with pytest.raises(IndexError):
        resolve_landmarks(np.zeros((5, 2)), {"x": -1})
