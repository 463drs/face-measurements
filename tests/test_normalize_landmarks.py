import math

import numpy as np
import pytest

from facemeasure.geometry import normalize_landmarks

R, L = "pupil_r", "pupil_l"

# Synthetic frontal layout, already normalized: reference points at (-0.5, 0) / (0.5, 0), y down.
CANONICAL = {
    R: np.array([-0.5, 0.0]),
    L: np.array([0.5, 0.0]),
    "nose_tip": np.array([0.0, 0.6]),
    "mouth_corner_r": np.array([-0.45, 1.1]),
    "mouth_corner_l": np.array([0.45, 1.1]),
}


def similarity(points: dict[str, np.ndarray], angle_deg: float, scale: float, shift) -> dict[str, np.ndarray]:
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return {n: rot @ p * scale + np.asarray(shift, dtype=float) for n, p in points.items()}


def test_canonical_is_fixed_point():
    norm = normalize_landmarks(CANONICAL)
    assert norm.points.keys() == CANONICAL.keys()
    for n, p in CANONICAL.items():
        np.testing.assert_allclose(norm.points[n], p, atol=1e-12)
    assert norm.roll_deg == pytest.approx(0.0)
    assert norm.ipd_px == pytest.approx(1.0)


@pytest.mark.parametrize("angle_deg, scale, shift", [
    (0.0, 10.0, (400.0, 300.0)),
    (0.0, 250.0, (0.0, 0.0)),
    (35.0, 10.0, (0.0, 0.0)),
    (-50.0, 80.0, (-50.0, 1200.0)),
    (12.5, 3.0, (7.0, -9.0)),
])
def test_invariant_to_similarity(angle_deg, scale, shift):
    norm = normalize_landmarks(similarity(CANONICAL, angle_deg, scale, shift))
    for n, p in CANONICAL.items():
        np.testing.assert_allclose(norm.points[n], p, atol=1e-9)
    assert norm.ipd_px == pytest.approx(scale)
    assert norm.roll_deg == pytest.approx(angle_deg)


@pytest.mark.parametrize("angle_deg", [10.0, -10.0, 45.0])
def test_roll_sign_positive_when_left_reference_is_lower(angle_deg):
    # Image y grows downward: positive roll puts the subject's left point (image right) lower.
    pts = similarity(CANONICAL, angle_deg, 100.0, (0.0, 0.0))
    norm = normalize_landmarks(pts)
    assert math.copysign(1.0, norm.roll_deg) == math.copysign(1.0, pts[L][1] - pts[R][1])
    assert norm.roll_deg == pytest.approx(angle_deg)


def test_swapped_sides_rejected_as_implausible_roll():
    swapped = dict(CANONICAL, **{R: CANONICAL[L], L: CANONICAL[R]})
    with pytest.raises(ValueError, match="implausible roll"):
        normalize_landmarks(similarity(swapped, 0.0, 100.0, (0.0, 0.0)))


@pytest.mark.parametrize("gap_px", [0.0, 0.5, 0.999])
def test_degenerate_ipd_rejected(gap_px):
    pts = {R: np.array([100.0, 100.0]), L: np.array([100.0 + gap_px, 100.0])}
    with pytest.raises(ValueError, match="degenerate"):
        normalize_landmarks(pts)


def test_extra_coordinates_ignored():
    pts = {n: np.append(p * 50.0, 7.0) for n, p in CANONICAL.items()}
    norm = normalize_landmarks(pts)
    for n, p in CANONICAL.items():
        assert norm.points[n].shape == (2,)
        np.testing.assert_allclose(norm.points[n], p, atol=1e-12)


def test_custom_reference_keys():
    renamed = {{R: "iris_r", L: "iris_l"}.get(n, n): p for n, p in CANONICAL.items()}
    norm = normalize_landmarks(similarity(renamed, 20.0, 40.0, (5.0, 5.0)), ref_r="iris_r", ref_l="iris_l")
    np.testing.assert_allclose(norm.points["iris_r"], [-0.5, 0.0], atol=1e-9)
    np.testing.assert_allclose(norm.points["nose_tip"], CANONICAL["nose_tip"], atol=1e-9)
    with pytest.raises(KeyError):
        normalize_landmarks(renamed)
