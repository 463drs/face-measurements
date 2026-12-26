"""Iris edge (limbus) on the original photo: brightness steps along rays, then a circle through them."""
from dataclasses import dataclass

import cv2
import numpy as np

RAY_ANGLES_DEG = np.arange(-20, 46, 2.5)  # from the eye axis, positive is down; the eyelids cover the rest
EYELID_MARGIN = 0.15  # of the iris radius: lashes, and the error of the eyelid points
MIN_RAYS_PER_SIDE = 6
MIN_EDGE_FRACTION = 0.7
MIN_EDGE_STEP = 10.0  # brightness levels across the edge; weaker steps are not an iris edge


class IrisNotFoundError(RuntimeError):
    """The iris edge is covered or too weak to measure."""


@dataclass(frozen=True)
class IrisFit:
    center: np.ndarray
    """(2,) x, y in image pixels."""
    diameter_px: float
    edge_points: np.ndarray
    """(M, 2) edge points the circle was fitted to, without the rejected ones."""
    edge_fraction: float
    """Share of the rays not covered by eyelids whose edge point lies on the circle."""


def fit_iris(
    image: np.ndarray, edge_a: np.ndarray, edge_b: np.ndarray, eye_contour: np.ndarray | None = None
) -> IrisFit:
    """Fit the iris in an RGB uint8 image, starting from two opposite, roughly known edge points.

    Rays that meet the iris edge outside `eye_contour`, a closed (N, 2) outline of the visible eye, are ignored.
    Raises IrisNotFoundError if the eyelids leave too few rays, or if fewer than `MIN_EDGE_FRACTION` of the
    remaining ones agree on one circle.
    """
    left, right = sorted((np.asarray(edge_a, dtype=np.float64), np.asarray(edge_b, dtype=np.float64)),
                         key=lambda p: p[0])
    center, radius = (left + right) / 2, float(np.linalg.norm(right - left)) / 2
    axis = (right - left) / (2 * radius)
    directions = _ray_directions(axis)

    # The second pass starts from the first circle, so it can search a narrower band.
    for r_min, r_max in ((0.6, 1.25), (0.8, 1.2)):
        visible = _visible_rays(center, radius, directions, eye_contour)
        if visible.sum(axis=1).min() < MIN_RAYS_PER_SIDE:
            raise IrisNotFoundError("iris edge not found: covered by the eyelids")
        points, clear = _edge_points(image, center, directions, r_min * radius, r_max * radius)
        points = points[clear & visible]
        fraction = len(points) / visible.sum()
        if fraction >= MIN_EDGE_FRACTION:
            center, radius, on_circle = _fit_circle(points)
            fraction = float(on_circle.sum() / visible.sum())
        if fraction < MIN_EDGE_FRACTION:
            raise IrisNotFoundError(f"iris edge not found: only {fraction:.0%} of the rays agree")
    return IrisFit(center=center, diameter_px=2 * radius, edge_points=points[on_circle], edge_fraction=fraction)


def refine_iris(
    image: np.ndarray, points: dict[str, np.ndarray], eye_contours: dict[str, np.ndarray] | None = None
) -> dict[str, np.ndarray]:
    """Copy of the named `points` with the four iris edge points moved onto the fitted circles.

    `eye_contours`: outlines for `fit_iris` under the keys "r" and "l".
    """
    out = dict(points)
    for side in "rl":
        nasal, temporal = points[f"iris_nasal_{side}"], points[f"iris_temporal_{side}"]
        fit = fit_iris(image, nasal, temporal, eye_contours[side] if eye_contours else None)
        half = (nasal - temporal) / np.linalg.norm(nasal - temporal) * fit.diameter_px / 2
        out[f"iris_nasal_{side}"] = fit.center + half
        out[f"iris_temporal_{side}"] = fit.center - half
    return out


def _ray_directions(axis: np.ndarray) -> np.ndarray:
    """(2, R, 2) unit vectors: rays to the image left, then to the right."""
    angles = np.radians(RAY_ANGLES_DEG)
    tilt = np.arctan2(axis[1], axis[0])
    right = tilt + angles
    left = tilt + np.pi - angles
    ray_angles = np.stack([left, right])
    return np.stack([np.cos(ray_angles), np.sin(ray_angles)], axis=-1)


def _visible_rays(
    center: np.ndarray, radius: float, directions: np.ndarray, eye_contour: np.ndarray | None
) -> np.ndarray:
    """(2, R) mask of the rays that cross the circle inside the eye, away from the eyelids."""
    if eye_contour is None:
        return np.ones(directions.shape[:2], dtype=bool)
    contour = np.asarray(eye_contour, dtype=np.float32)
    crossings = (center + directions * radius).reshape(-1, 2)
    depth = [cv2.pointPolygonTest(contour, (float(x), float(y)), True) for x, y in crossings]
    return (np.array(depth) >= EYELID_MARGIN * radius).reshape(directions.shape[:2])


def _edge_points(
    image: np.ndarray, center: np.ndarray, directions: np.ndarray, r_min: float, r_max: float
) -> tuple[np.ndarray, np.ndarray]:
    """The strongest dark-to-bright step on each ray -> (2, R, 2) points, (2, R) mask of the clear ones."""
    radii = np.linspace(r_min, r_max, 128)
    step = radii[1] - radii[0]
    reach = len(radii) // 8
    red = image[..., 0]  # brown and blue irises both contrast with the sclera in red

    points, clear = [], []
    for fan in directions:
        xy = (center + fan[:, None] * radii[:, None]).astype(np.float32)
        profiles = cv2.remap(red, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        profiles = cv2.GaussianBlur(profiles, (0, 0), sigmaX=0.04 * r_max / step, sigmaY=1.0)
        best = np.gradient(profiles, axis=1).argmax(axis=1)
        rays = np.arange(len(best))
        inside, outside = np.maximum(best - reach, 0), np.minimum(best + reach, len(radii) - 1)
        rise = profiles[rays, outside] - profiles[rays, inside]
        clear.append((rise >= MIN_EDGE_STEP) & (best > 0) & (best < len(radii) - 1))
        points.append(center + fan * radii[best, None])
    return np.stack(points), np.stack(clear)


def _fit_circle(points: np.ndarray, iterations: int = 20) -> tuple[np.ndarray, float, np.ndarray]:
    """Least-squares circle with Tukey weights -> center, radius, mask of the points it kept."""
    origin = points.mean(axis=0)
    p = points - origin
    design = np.column_stack([2 * p, np.ones(len(p))])
    target = (p ** 2).sum(axis=1)
    weights = np.ones(len(p))
    for _ in range(iterations):
        w = np.sqrt(weights)
        (cx, cy, c), *_ = np.linalg.lstsq(design * w[:, None], target * w, rcond=None)
        radius = float(np.sqrt(c + cx ** 2 + cy ** 2))
        residual = np.hypot(p[:, 0] - cx, p[:, 1] - cy) - radius
        limit = np.clip(4.685 * 1.4826 * np.median(np.abs(residual)), 0.03 * radius, 0.15 * radius)
        weights = np.clip(1 - (residual / limit) ** 2, 0, None) ** 2
    return origin + (cx, cy), radius, np.abs(residual) < 0.05 * radius

