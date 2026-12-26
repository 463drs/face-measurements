"""Simple 3D face with known PD and pose, projected without perspective."""
import cv2
import numpy as np

from facemeasure.schemas import FACEMESH478_EYE_CONTOURS, FACEMESH478_NAMES
from facemeasure.structures import Landmarks

PD_MM, IRIS_MM = 63.0, 11.7
SIZE = 1100

HEAD_MM = {
    "eye_outer_r": (-46, 0, 0), "eye_outer_l": (46, 0, 0), "nose_bridge": (0, 0, -8),
    "mouth_corner_r": (-25, 65, 0), "mouth_corner_l": (25, 65, 0), "chin": (0, 105, 0), "forehead": (0, -70, 0),
}


def rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    y, p, r = np.radians([yaw, pitch, roll])
    turn = np.array([[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]])
    nod = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    tilt = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return tilt @ nod @ turn


def face(yaw=0.0, pitch=0.0, roll=0.0, px_per_mm=10.0, pd_mm=PD_MM, iris_mm=(IRIS_MM, IRIS_MM)):
    """RGB image and its landmarks. The irises face the camera whatever the head pose."""
    to_image = rotation(yaw, pitch, roll) * px_per_mm
    points = np.zeros((478, 3))
    for name, xyz in HEAD_MM.items():
        points[FACEMESH478_NAMES[name]] = to_image @ xyz

    image = np.full((SIZE, SIZE), 200.0)
    y, x = np.mgrid[:SIZE, :SIZE] - SIZE / 2
    along = np.array([np.cos(np.radians(roll)), np.sin(np.radians(roll)), 0])
    for side, sign, diameter in (("r", -1, iris_mm[0]), ("l", 1, iris_mm[1])):
        pupil = to_image @ (sign * pd_mm / 2, 0, 0)
        half = along * diameter / 2 * px_per_mm
        points[FACEMESH478_NAMES[f"pupil_{side}"]] = pupil
        points[FACEMESH478_NAMES[f"iris_nasal_{side}"]] = pupil - sign * half
        points[FACEMESH478_NAMES[f"iris_temporal_{side}"]] = pupil + sign * half
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        outline = np.stack([14 * np.cos(angles), 9 * np.sin(angles), 0 * angles], axis=1) * px_per_mm
        points[list(FACEMESH478_EYE_CONTOURS[side])] = pupil + outline
        # Not cv2.circle: it draws about 1.2 px too wide.
        image -= 140 * np.clip(diameter / 2 * px_per_mm + 0.5 - np.hypot(x - pupil[0], y - pupil[1]), 0, 1)

    points[:, :2] += SIZE / 2
    points = points.astype(np.float32)
    image = cv2.GaussianBlur(image, (0, 0), 1).round().astype(np.uint8)
    return np.repeat(image[..., None], 3, axis=2), Landmarks(points[:, :2], "facemesh478", depth=points[:, 2])
