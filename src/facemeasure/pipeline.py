"""Photo -> pupillary distance, or the reason why it cannot be measured."""
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .detectors import Detector
from .geometry import normalize_landmarks
from .iris import IrisNotFoundError, refine_iris
from .landmarks import LandmarkModel, NoFaceError
from .measurements import estimate_pd
from .pose import HeadPose, estimate_pose
from .schemas import FACEMESH478_EYE_CONTOURS, FACEMESH478_NAMES, resolve_landmarks
from .selectors import TargetSelector
from .structures import Landmarks


class RejectReason(StrEnum):
    NO_FACE = "no_face"
    HEAD_POSE = "head_pose"
    IRIS_NOT_FOUND = "iris_not_found"
    IRIS_TOO_SMALL = "iris_too_small"
    IRIS_MISMATCH = "iris_mismatch"
    IMPLAUSIBLE_PD = "implausible_pd"


@dataclass(frozen=True)
class PdLimits:
    """Photos outside these limits are rejected. How they were chosen: docs/decisions.md."""

    max_yaw_deg: float = 10.0
    max_pitch_deg: float = 25.0
    max_roll_deg: float = 45.0
    min_iris_px: float = 30.0
    max_iris_mismatch: float = 0.05
    """Difference between the two iris diameters, as a share of their mean."""
    min_pd_mm: float = 50.0
    max_pd_mm: float = 80.0


@dataclass(frozen=True)
class PdResult:
    """Exactly one of `pd_mm` and `reject_reason` is set."""

    pd_mm: float | None = None
    """Corrected for head yaw, not for eye convergence."""
    reject_reason: RejectReason | None = None
    detail: str = ""
    """What exactly failed, for logs."""
    pose: HeadPose | None = None
    """None if no face was found."""
    iris_px: float | None = None
    """Mean iris diameter; None if it was not measured."""

    def __post_init__(self):
        if (self.pd_mm is None) == (self.reject_reason is None):
            raise ValueError("exactly one of pd_mm and reject_reason must be set")


def measure_pd(
    image: np.ndarray,
    detector: Detector,
    selector: TargetSelector,
    landmark_model: LandmarkModel,
    limits: PdLimits = PdLimits(),
) -> PdResult:
    """PD of the selected face in an RGB uint8 image. A bad photo is a rejection, not an exception."""
    detection = selector(detector(image)).detection
    if detection is None:
        return PdResult(reject_reason=RejectReason.NO_FACE, detail="no detection")
    try:
        landmarks = landmark_model(image, detection)
    except NoFaceError as e:
        return PdResult(reject_reason=RejectReason.NO_FACE, detail=str(e))
    return pd_from_landmarks(image, landmarks, limits)


def pd_from_landmarks(image: np.ndarray, landmarks: Landmarks, limits: PdLimits = PdLimits()) -> PdResult:
    """The part of `measure_pd` after the networks."""
    pose = estimate_pose(landmarks)
    for name, angle, limit in (("yaw", pose.yaw, limits.max_yaw_deg), ("pitch", pose.pitch, limits.max_pitch_deg),
                               ("roll", pose.roll, limits.max_roll_deg)):
        if abs(angle) > limit:
            return PdResult(reject_reason=RejectReason.HEAD_POSE, detail=f"{name} {angle:.1f}°", pose=pose)

    points = resolve_landmarks(landmarks.points, FACEMESH478_NAMES)
    eye_contours = {side: landmarks.points[list(idx)] for side, idx in FACEMESH478_EYE_CONTOURS.items()}
    try:
        points = refine_iris(image, points, eye_contours)
    except IrisNotFoundError as e:
        return PdResult(reject_reason=RejectReason.IRIS_NOT_FOUND, detail=str(e), pose=pose)

    pd = estimate_pd(normalize_landmarks(points))
    iris_px = (pd.iris_r_px + pd.iris_l_px) / 2
    mismatch = abs(pd.iris_r_px - pd.iris_l_px) / iris_px
    # The eyes still look at the camera, so the turn shortens the pupil distance but not the irises.
    pd_mm = pd.pd_mm / float(np.cos(np.radians(pose.yaw)))

    if iris_px < limits.min_iris_px:
        reason, detail = RejectReason.IRIS_TOO_SMALL, f"iris {iris_px:.1f} px"
    elif mismatch > limits.max_iris_mismatch:
        reason, detail = RejectReason.IRIS_MISMATCH, f"iris diameters differ by {mismatch:.1%}"
    elif not limits.min_pd_mm <= pd_mm <= limits.max_pd_mm:
        reason, detail = RejectReason.IMPLAUSIBLE_PD, f"PD {pd_mm:.1f} mm"
    else:
        return PdResult(pd_mm=pd_mm, pose=pose, iris_px=iris_px)
    return PdResult(reject_reason=reason, detail=detail, pose=pose, iris_px=iris_px)
