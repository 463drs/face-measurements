"""Head rotation from the 3D points of the Face Mesh network."""
from dataclasses import dataclass

import numpy as np

from .schemas import FACEMESH478_NAMES, resolve_landmarks
from .structures import Landmarks


@dataclass(frozen=True)
class HeadPose:
    """Degrees, relative to the camera; all zero for a frontal face."""

    yaw: float
    """Positive: turned to the subject's left."""
    pitch: float
    """Positive: chin up. Depends on the face shape: ±5° between people looking straight."""
    roll: float
    """Positive: the subject's left eye is lower in the image."""


def estimate_pose(landmarks: Landmarks) -> HeadPose:
    """Needs `facemesh478` landmarks with depth."""
    if landmarks.schema != "facemesh478" or landmarks.depth is None:
        raise ValueError(f"head pose needs facemesh478 landmarks with depth, got {landmarks.schema!r}")
    p = resolve_landmarks(np.column_stack([landmarks.points, landmarks.depth]).astype(np.float64), FACEMESH478_NAMES)

    across = _unit(_unit(p["eye_outer_l"] - p["eye_outer_r"]) + _unit(p["mouth_corner_l"] - p["mouth_corner_r"]))
    down = p["chin"] - p["forehead"]
    down = _unit(down - across * (down @ across))
    back = np.cross(across, down)

    roll = np.arctan2(across[1], across[0])
    back_y = np.cos(roll) * back[1] - np.sin(roll) * back[0]
    return HeadPose(
        yaw=float(np.degrees(np.arcsin(np.clip(across[2], -1, 1)))),
        pitch=float(np.degrees(np.arcsin(np.clip(back_y, -1, 1)))),
        roll=float(np.degrees(roll)),
    )


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)
