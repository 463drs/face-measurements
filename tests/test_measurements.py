import math

import numpy as np
import pytest

from facemeasure.geometry import normalize_landmarks
from facemeasure.measurements import MEASUREMENTS, Measurement, dist, measure
from facemeasure.schemas import IBUG68_LANDMARKS, resolve_landmarks
from facemeasure.structures import NormalizedLandmarks

# Values on the mean 300W shape (conftest `FRONTAL_IBUG68`), in IPD units.
FRONTAL_EXPECTED = {
    "mouth_width": 0.94,
    "nose_width": 0.55,
    "eye_r_width": 0.46,
    "eye_l_width": 0.46,
    "inner_canthal_distance": 0.53,
}


def _swap_side(name: str) -> str:
    """eye_r_outer -> eye_l_outer etc.: swap the subject-side token."""
    return "_".join({"r": "l", "l": "r"}.get(t, t) for t in name.split("_"))


def test_measurement_names_unique():
    names = [m.name for m in MEASUREMENTS]
    assert len(names) == len(set(names))


def test_measurement_points_exist_in_ibug68():
    for m in MEASUREMENTS:
        assert m.points, m.name
        for p in m.points:
            assert p in IBUG68_LANDMARKS, f"{m.name}: unknown point {p!r}"


def test_frontal_values(frontal):
    out = measure(normalize_landmarks(frontal))
    assert out.keys() == FRONTAL_EXPECTED.keys()
    for name, expected in FRONTAL_EXPECTED.items():
        assert out[name] == pytest.approx(expected, abs=0.01), name


@pytest.mark.parametrize("angle_deg, scale, shift", [
    (0.0, 250.0, (400.0, 300.0)),
    (25.0, 80.0, (-50.0, 1200.0)),
    (-40.0, 3.0, (0.0, 0.0)),
])
def test_invariant_to_similarity(frontal_ibug68, angle_deg, scale, shift):
    ref = measure(normalize_landmarks(resolve_landmarks(frontal_ibug68, IBUG68_LANDMARKS)))
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    pts = (frontal_ibug68.astype(np.float64) @ rot.T * scale + shift).astype(np.float32)
    out = measure(normalize_landmarks(resolve_landmarks(pts, IBUG68_LANDMARKS)))
    for name in ref:
        assert out[name] == pytest.approx(ref[name], abs=1e-5), name


def test_mirror_swaps_sides(frontal_ibug68):
    frontal_ibug68[36, 0] -= 0.1  # make the right eye wider than the left
    named = resolve_landmarks(frontal_ibug68, IBUG68_LANDMARKS)
    mirrored = {n: named[_swap_side(n)] * np.array([-1, 1], dtype=np.float32) for n in named}

    out = measure(normalize_landmarks(named))
    out_m = measure(normalize_landmarks(mirrored))
    assert out["eye_r_width"] > out["eye_l_width"] + 0.05
    assert out_m["eye_r_width"] == pytest.approx(out["eye_l_width"], abs=1e-6)
    assert out_m["eye_l_width"] == pytest.approx(out["eye_r_width"], abs=1e-6)
    for name in ("mouth_width", "nose_width", "inner_canthal_distance"):
        assert out_m[name] == pytest.approx(out[name], abs=1e-6), name


def test_missing_point_gives_nan(frontal):
    del frontal["nostril_l"]
    out = measure(normalize_landmarks(frontal))
    assert math.isnan(out["nose_width"])
    for name in FRONTAL_EXPECTED.keys() - {"nose_width"}:
        assert out[name] == pytest.approx(FRONTAL_EXPECTED[name], abs=0.01), name


def test_custom_measurement_gets_points_in_order():
    norm = NormalizedLandmarks(
        points={"a": np.array([0.0, 0.0]), "b": np.array([3.0, 4.0]), "c": np.array([0.0, 2.0])},
        roll_deg=0.0, ipd_px=1.0,
    )
    ms = (
        Measurement("ab", ("a", "b"), dist),
        Measurement("dy_cb", ("c", "b"), lambda c, b: b[1] - c[1]),
    )
    assert measure(norm, ms) == {"ab": 5.0, "dy_cb": 2.0}


def test_duplicate_names_rejected():
    norm = NormalizedLandmarks(points={"a": np.zeros(2)}, roll_deg=0.0, ipd_px=1.0)
    with pytest.raises(ValueError, match="duplicate"):
        measure(norm, (Measurement("x", ("a", "a"), dist), Measurement("x", ("a", "a"), dist)))
