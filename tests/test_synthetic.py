import cv2
import numpy as np
import pytest

from scripts.synthetic import generate
from scripts.synthetic.degrade import degrade
from scripts.synthetic.generate import CLOTHES, SERIES, TRUTH, clean_params, mixed_params, read_truth, write_truth


@pytest.mark.parametrize("params", SERIES.values())
def test_same_seed_gives_same_face(params):
    assert params(7) == params(7)
    assert params(7) != params(8)


def test_mixed_changes_conditions_but_not_the_face():
    clean, mixed = clean_params(7), mixed_params(7)
    assert {k for k in clean if clean[k] != mixed[k]} == {"image_id", "distance_mm"}


def test_mixed_faces_are_dressed_and_in_range():
    for face in map(mixed_params, range(300)):
        assert face["clothes"] in CLOTHES[face["gender"]]
        assert 250 <= face["distance_mm"] <= 1200
        assert max(abs(face[f"{angle}_deg"]) for angle in ("yaw", "pitch", "roll")) <= 20


@pytest.mark.parametrize("series", SERIES)
def test_table_restores_parameters_exactly(series, tmp_path, monkeypatch):
    monkeypatch.setattr(generate, "SYNTHETIC", tmp_path)
    (tmp_path / series).mkdir()
    rows = [SERIES[series](seed) | {k: 1 / 3 for k in TRUTH} for seed in (2, 0, 1)]
    write_truth(series, rows)
    assert read_truth(series) == [rows[1], rows[2], rows[0]]


@pytest.mark.parametrize("series", SERIES)
def test_stored_truth_is_consistent(series):
    rows = read_truth(series)
    assert len({r["image_id"] for r in rows}) == len(rows) >= 30
    for r in rows:
        assert abs(r["iris_mm"] - 11.7) < 0.02
        pd_px = np.hypot(r["iris_l_x_px"] - r["iris_r_x_px"], r["iris_l_y_px"] - r["iris_r_y_px"])
        seen_mm = pd_px * r["distance_mm"] / r["focal_px"] / np.cos(np.radians(r.get("yaw_deg", 0)))
        # Not exact: the iris is behind the eye front that `distance_mm` is measured to, and one eye can be closer.
        assert seen_mm / r["pd_mm"] == pytest.approx(1, abs=0.01 if series == "clean" else 0.04)


def test_degrade_is_repeatable_and_keeps_geometry():
    image = np.full((200, 300, 3), 200, np.uint8)
    cv2.circle(image, (150, 100), 30, (40, 40, 40), -1)
    face = {"seed": 3, "warmth": 1.05, "blur_px": 1.5, "noise": 10.0, "jpeg_quality": 60}
    assert degrade(image, face) == degrade(image, face)
    out = cv2.imdecode(np.frombuffer(degrade(image, face), np.uint8), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.nonzero(cv2.GaussianBlur(out, (0, 0), 1) < 120)
    assert (xs.mean(), ys.mean()) == pytest.approx((150, 100), abs=0.3)
    assert 2 * np.sqrt(len(xs) / np.pi) == pytest.approx(60, abs=1.5)
