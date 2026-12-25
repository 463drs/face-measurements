import cv2
import numpy as np
import pytest

from facemeasure.iris import fit_iris, refine_iris

CENTER, RADIUS = np.array([200.3, 150.6]), 55.0


def eye(eyelid: bool = False, glare: bool = False) -> np.ndarray:
    """Dark iris with a pupil on a bright sclera, slightly blurred and noisy."""
    y, x = np.mgrid[:300, :400]
    r = np.hypot(x - CENTER[0], y - CENTER[1])
    image = np.where(r < 20, 15.0, np.where(r < RADIUS, 60.0, 170.0))
    if eyelid:
        image[y < CENTER[1] - 15] = 120.0
    if glare:
        image[np.hypot(x - CENTER[0] - 50, y - CENTER[1] - 10) < 9] = 255.0
    image = cv2.GaussianBlur(image, (0, 0), 2) + np.random.default_rng(0).normal(0, 4, image.shape)
    return np.repeat(np.clip(image, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


def edges(width: float, roll_deg: float = 0.0, shift=(0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    half = width / 2 * np.array([np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))])
    return CENTER + shift - half, CENTER + shift + half


@pytest.mark.parametrize("kwargs", [{}, {"eyelid": True}, {"glare": True}])
@pytest.mark.parametrize("start", [
    edges(110), edges(130), edges(100), edges(125, shift=(4, -3)), edges(125, roll_deg=20),
])
def test_recovers_circle_from_rough_start(kwargs, start):
    fit = fit_iris(eye(**kwargs), *start)
    assert fit.diameter_px == pytest.approx(2 * RADIUS, rel=0.02)
    np.testing.assert_allclose(fit.center, CENTER, atol=1.5)


def eye_outline(top: float, bottom: float) -> np.ndarray:
    """Eye opening from `top` to `bottom` px relative to the iris centre."""
    return CENTER + np.array([(-120, 0), (-60, top), (60, top), (120, 0), (60, bottom), (-60, bottom)], dtype=float)


def test_ignores_rays_covered_by_eyelids():
    image = eye()
    image[int(CENTER[1]) + 15:] = 230  # lower lid
    with pytest.raises(RuntimeError):
        fit_iris(image, *edges(120))
    fit = fit_iris(image, *edges(120), eye_outline(-40, 15))
    assert fit.diameter_px == pytest.approx(2 * RADIUS, rel=0.03)


def test_nearly_closed_eye_raises():
    with pytest.raises(RuntimeError, match="eyelids"):
        fit_iris(eye(), *edges(110), eye_outline(-10, 10))


def test_order_of_edges_does_not_matter():
    a, b = edges(125)
    assert fit_iris(eye(), a, b).diameter_px == fit_iris(eye(), b, a).diameter_px


@pytest.mark.parametrize("image", [
    np.full((300, 400, 3), 128, dtype=np.uint8),
    np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8),
    np.repeat(np.linspace(0, 255, 400, dtype=np.uint8)[None, :, None], 300, axis=0).repeat(3, axis=2),
], ids=["flat", "noise", "gradient"])
def test_no_iris_raises(image):
    with pytest.raises(RuntimeError, match="iris edge"):
        fit_iris(image, *edges(110))


def test_refine_iris_moves_only_iris_points():
    a, b = edges(130)
    points = {"iris_temporal_r": a, "iris_nasal_r": b, "iris_nasal_l": a, "iris_temporal_l": b, "pupil_r": CENTER}
    refined = refine_iris(eye(), points)
    for side in "rl":
        width = np.linalg.norm(refined[f"iris_nasal_{side}"] - refined[f"iris_temporal_{side}"])
        assert width == pytest.approx(2 * RADIUS, rel=0.02)
    assert refined["iris_temporal_r"][0] < refined["iris_nasal_r"][0]
    assert refined["iris_nasal_l"][0] < refined["iris_temporal_l"][0]
    np.testing.assert_array_equal(refined["pupil_r"], points["pupil_r"])
    np.testing.assert_array_equal(points["iris_nasal_r"], b)
