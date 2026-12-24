"""Box and crop helpers. Boxes are `x1, y1, x2, y2` in continuous pixel coordinates."""
from typing import Literal, Sequence
from .structures import CropResult, NormalizedLandmarks

import cv2
import numpy as np


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Area of (..., 4) boxes -> (...); degenerate boxes (x2 < x1 or y2 < y1) have area 0."""
    boxes = np.asarray(boxes)
    return np.clip(boxes[..., 2] - boxes[..., 0], 0, None) * np.clip(boxes[..., 3] - boxes[..., 1], 0, None)


def apply_affine(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a (2, 3) affine `matrix` to (N, 2) `points` -> (N, 2) float64."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    matrix = np.asarray(matrix, dtype=np.float64)
    return points @ matrix[:, :2].T + matrix[:, 2]



def crop_square(
    image: np.ndarray,
    box: np.ndarray | Sequence[float],
    *,
    scale: float = 1.25,
    size_mode: Literal["max", "sum"] = "max",
    center_shift_y: float = 0.0,
    roll_deg: float = 0.0,
    output_size: int = 256,
    interpolation: int = cv2.INTER_LINEAR,
    border_value: float = 0,
) -> CropResult:
    """Cut a square around `box` and resize it to `output_size` x `output_size`.

    The square is centered on the box center, shifted by `center_shift_y * h` along its own
    vertical axis (negative moves it up), rotated by `roll_deg` (positive: the subject's left
    eye is lower in the image, upright in the crop), and has side `scale * face_size` source pixels, where
    face_size is `max(w, h)` ("max") or `w + h` ("sum"). Scaling is isotropic. Integer
    coordinates are pixel centers (OpenCV convention): the square's center maps to
    `((output_size - 1) / 2, (output_size - 1) / 2)`. Parts of the square outside the
    image are filled with `border_value`; the square is never shifted or clipped to fit.
    `image` is not modified.
    """
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise TypeError(f"image must be a uint8 np.ndarray, got {type(image).__name__} "
                        f"{getattr(image, 'dtype', None)}")
    if not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError(f"image must have shape (H, W) or (H, W, 3), got {image.shape}")

    box = np.asarray(box, dtype=np.float64)
    if box.shape != (4,):
        raise ValueError(f"box must have 4 values (x1, y1, x2, y2), got shape {box.shape}")
    x1, y1, x2, y2 = box
    if not (x2 > x1 and y2 > y1):
        raise ValueError(f"box must satisfy x2 > x1 and y2 > y1, got {box}")

    output_size = int(output_size)

    w, h = x2 - x1, y2 - y1
    if size_mode == "max":
        face_size = max(w, h)
    elif size_mode == "sum":
        face_size = w + h

    roll = np.radians(roll_deg)
    cos, sin = np.cos(roll), np.sin(roll)
    cx = (x1 + x2) / 2 - sin * center_shift_y * h
    cy = (y1 + y2) / 2 + cos * center_shift_y * h
    side = scale * face_size
    s = output_size / side
    c_out = (output_size - 1) / 2

    matrix = np.array([[s * cos, s * sin, c_out - s * (cos * cx + sin * cy)],
                       [-s * sin, s * cos, c_out - s * (cos * cy - sin * cx)]], dtype=np.float64)
    inverse = cv2.invertAffineTransform(matrix).astype(np.float64)

    # A bare scalar borderValue only fills the first channel in OpenCV; broadcast it.
    border = (float(border_value),) * 4
    crop = cv2.warpAffine(
        np.ascontiguousarray(image), matrix, (output_size, output_size),
        flags=interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=border,
    )
    matrix.setflags(write=False)
    inverse.setflags(write=False)
    return CropResult(image=crop, matrix=matrix, inverse=inverse)



def normalize_landmarks(
    landmarks: dict[str, np.ndarray], ref_r: str = "pupil_r", ref_l: str = "pupil_l"
) -> NormalizedLandmarks:
    """Map named landmarks into the frame where `ref_r` is at (-0.5, 0) and `ref_l` at (0.5, 0).

    The similarity transform removes translation, roll and scale; lengths come out in units of
    the `ref_r`-`ref_l` distance (`ipd_px` pixels). Only the first two coordinates of each point
    are used. `ref_r` / `ref_l` are the subject's right / left. Raises ValueError if the two
    references are less than 1 px apart, or if the roll exceeds 60 degrees (usually swapped sides).
    """
    c_r = landmarks[ref_r][:2]
    c_l = landmarks[ref_l][:2]
    c = (c_r + c_l) / 2
    v = c_l - c_r
    ipd = float(np.linalg.norm(v))
    if ipd < 1.0:
        raise ValueError(f"degenerate reference points {ref_r!r}/{ref_l!r}, ipd={ipd:.3f}px")

    cos_psi, sin_psi = v / ipd
    R = np.array([[cos_psi, sin_psi],
                  [-sin_psi, cos_psi]])

    names = list(landmarks)
    P = np.stack([landmarks[n][:2] for n in names])     # (N, 2)
    Q = (P - c) @ R.T / ipd     # (N, 2)
    roll = float(np.degrees(np.arctan2(v[1], v[0])))
    if abs(roll) > 60:  # or check that points["nose_tip"][1] > 0
        raise ValueError(f"implausible roll {roll:.1f}°: mirrored image or swapped left/right?")
    return NormalizedLandmarks(
        points=dict(zip(names, Q)),
        roll_deg=roll,
        ipd_px=ipd,
    )