import numpy as np
import pytest

from facemeasure.schemas import IBUG68_LANDMARKS, num_points, resolve_landmarks

# Mean of the 599 300W ground-truth shapes (`data/processed/300w.parquet`), each aligned so the
# eye-contour centers lie at (-0.5, 0) and (0.5, 0). Image coordinates: y grows downward.
FRONTAL_IBUG68 = np.array([
    [-1.19, +0.04], [-1.19, +0.36], [-1.15, +0.68], [-1.09, +1.00],  # 0-3
    [-0.96, +1.29], [-0.78, +1.54], [-0.55, +1.75], [-0.29, +1.91],  # 4-7
    [+0.02, +1.96], [+0.32, +1.90], [+0.57, +1.74], [+0.78, +1.53],  # 8-11
    [+0.96, +1.28], [+1.08, +0.99], [+1.15, +0.68], [+1.18, +0.36],  # 12-15
    [+1.19, +0.05], [-0.92, -0.22], [-0.78, -0.35], [-0.57, -0.38],  # 16-19
    [-0.36, -0.36], [-0.18, -0.28], [+0.18, -0.29], [+0.37, -0.37],  # 20-23
    [+0.59, -0.39], [+0.79, -0.34], [+0.92, -0.22], [+0.01, -0.06],  # 24-27
    [+0.00, +0.13], [+0.01, +0.32], [+0.01, +0.52], [-0.28, +0.68],  # 28-31
    [-0.14, +0.74], [+0.00, +0.77], [+0.15, +0.74], [+0.27, +0.69],  # 32-35
    [-0.73, +0.01], [-0.59, -0.06], [-0.41, -0.06], [-0.27, +0.03],  # 36-39
    [-0.41, +0.04], [-0.59, +0.04], [+0.26, +0.03], [+0.42, -0.06],  # 40-43
    [+0.59, -0.06], [+0.72, +0.01], [+0.59, +0.05], [+0.42, +0.04],  # 44-47
    [-0.47, +1.12], [-0.30, +1.00], [-0.13, +0.95], [-0.00, +0.97],  # 48-51
    [+0.13, +0.95], [+0.31, +1.00], [+0.47, +1.11], [+0.31, +1.31],  # 52-55
    [+0.14, +1.39], [-0.01, +1.40], [-0.14, +1.39], [-0.31, +1.30],  # 56-59
    [-0.40, +1.12], [-0.13, +1.05], [-0.00, +1.06], [+0.13, +1.05],  # 60-63
    [+0.40, +1.12], [+0.13, +1.24], [-0.01, +1.25], [-0.14, +1.24],  # 64-67
], dtype=np.float32)


@pytest.fixture
def frontal() -> dict[str, np.ndarray]:
    return resolve_landmarks(FRONTAL_IBUG68, IBUG68_LANDMARKS)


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


def test_resolve_shapes_and_dtype():
    out = resolve_landmarks(FRONTAL_IBUG68, IBUG68_LANDMARKS)
    assert out.keys() == IBUG68_LANDMARKS.keys()
    for v in out.values():
        assert v.shape == (2,) and v.dtype == np.float32


def test_resolve_any_point_dim_and_schema():
    pts = np.arange(15, dtype=np.float64).reshape(5, 3)
    out = resolve_landmarks(pts, {"a": 4, "b": (0, 2)})
    np.testing.assert_array_equal(out["a"], pts[4])
    np.testing.assert_allclose(out["b"], (pts[0] + pts[2]) / 2)


def test_resolve_tuple_is_mean(frontal):
    np.testing.assert_allclose(frontal["eye_r_center"], FRONTAL_IBUG68[36:42].mean(0))
    np.testing.assert_allclose(frontal["eye_l_center"], FRONTAL_IBUG68[42:48].mean(0))
    np.testing.assert_allclose(frontal["eyes_midpoint"], FRONTAL_IBUG68[36:48].mean(0))


def test_resolve_returns_copies():
    pts = FRONTAL_IBUG68.copy()
    out = resolve_landmarks(pts, {"chin": 8})
    out["chin"][:] = 0
    np.testing.assert_array_equal(pts, FRONTAL_IBUG68)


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
