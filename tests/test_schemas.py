import numpy as np
import pytest

from facemeasure.schemas import IBUG68_LANDMARKS, num_points, resolve_landmarks


def test_ibug68_indices_in_range():
    n = num_points("ibug68")
    for name, idx in IBUG68_LANDMARKS.items():
        flat = idx if isinstance(idx, tuple) else (idx,)
        assert flat, name
        assert all(isinstance(i, int) and 0 <= i < n for i in flat), name


def test_ibug68_single_points_unique():
    # Names are unique by construction (dict keys); no two names should alias the same landmark.
    singles = [i for i in IBUG68_LANDMARKS.values() if isinstance(i, int)]
    assert len(singles) == len(set(singles))


def test_resolve_shapes_and_dtype(frontal_ibug68):
    out = resolve_landmarks(frontal_ibug68, IBUG68_LANDMARKS)
    assert out.keys() == IBUG68_LANDMARKS.keys()
    for v in out.values():
        assert v.shape == (2,) and v.dtype == np.float32


def test_resolve_any_point_dim_and_schema():
    pts = np.arange(15, dtype=np.float64).reshape(5, 3)
    out = resolve_landmarks(pts, {"a": 4, "b": (0, 2)})
    np.testing.assert_array_equal(out["a"], pts[4])
    np.testing.assert_allclose(out["b"], (pts[0] + pts[2]) / 2)


def test_resolve_tuple_is_mean(frontal, frontal_ibug68):
    np.testing.assert_allclose(frontal["eye_r_center"], frontal_ibug68[36:42].mean(0))
    np.testing.assert_allclose(frontal["eye_l_center"], frontal_ibug68[42:48].mean(0))
    np.testing.assert_allclose(frontal["eyes_midpoint"], frontal_ibug68[36:48].mean(0))


def test_resolve_returns_copies(frontal_ibug68):
    pts = frontal_ibug68.copy()
    out = resolve_landmarks(pts, {"chin": 8})
    out["chin"][:] = 0
    np.testing.assert_array_equal(pts, frontal_ibug68)


def test_resolve_rejects_out_of_range():
    with pytest.raises(IndexError, match="'x'"):
        resolve_landmarks(np.zeros((5, 2)), {"x": 5})
    with pytest.raises(IndexError):
        resolve_landmarks(np.zeros((5, 2)), {"x": -1})


@pytest.mark.parametrize("r, l", [
    ("eye_r_outer", "eye_l_outer"),
    ("eye_r_inner", "eye_l_inner"),
    ("eye_r_center", "eye_l_center"),
    ("brow_r_outer", "brow_l_outer"),
    ("mouth_corner_r", "mouth_corner_l"),
    ("nostril_r", "nostril_l"),
    ("jaw_r_angle", "jaw_l_angle"),
])
def test_frontal_subject_right_is_image_left(frontal, r, l):
    assert frontal[r][0] < frontal[l][0]


@pytest.mark.parametrize("outer, inner", [("eye_r_outer", "eye_r_inner"), ("eye_l_outer", "eye_l_inner")])
def test_frontal_outer_eye_corner_farther_from_midpoint(frontal, outer, inner):
    mid = frontal["eyes_midpoint"]
    assert np.linalg.norm(frontal[outer] - mid) > np.linalg.norm(frontal[inner] - mid)


@pytest.mark.parametrize("upper, lower", [
    ("eye_r_upper_outer", "eye_r_lower_outer"),  # 37 / 41
    ("eye_r_upper_inner", "eye_r_lower_inner"),  # 38 / 40
    ("eye_l_upper_inner", "eye_l_lower_inner"),  # 43 / 47
    ("eye_l_upper_outer", "eye_l_lower_outer"),  # 44 / 46
])
def test_frontal_upper_lid_above_lower(frontal, upper, lower):
    assert frontal[upper][1] < frontal[lower][1]


def test_frontal_vertical_order(frontal):
    y = {k: v[1] for k, v in frontal.items()}
    assert y["upper_lip_top"] < y["upper_lip_inner"] < y["lower_lip_inner"] < y["lower_lip_bottom"]
    assert y["nose_bridge_top"] < y["nose_tip"] < y["chin"]
