"""Google's Face Mesh V2 network (478 points with irises), run with ONNX Runtime."""
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ..config import PROJECT_ROOT
from ..geometry import apply_affine, crop_square
from ..structures import Detection, Landmarks
from .base import LandmarkModel, NoFaceError

# Built by scripts/export_facemesh_onnx.py.
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarks_detector.onnx"

INPUT_SIZE = 256


class FaceMeshModel(LandmarkModel):
    """Needs a detection with yunet5 keypoints: the crop is rotated to make the eye line horizontal.

    The default crop is tuned to YuNet boxes, see docs/decisions.md.
    """

    schema = "facemesh478"

    def __init__(
        self,
        model_path: str | Path | None = None,
        crop_scale: float = 1.2,
        crop_shift_y: float = 0.05,
        min_face_logit: float = 0.0,
    ):
        """`crop_scale` and `crop_shift_y` are passed to `crop_square`; `min_face_logit` 0 is probability 0.5."""
        self.crop_scale = crop_scale
        self.crop_shift_y = crop_shift_y
        self.min_face_logit = min_face_logit
        path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if not path.is_file():
            hint = " (see scripts/export_facemesh_onnx.py)" if path == DEFAULT_MODEL_PATH else ""
            raise FileNotFoundError(f"Face Mesh model not found at {path}{hint}")
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

    def _predict(self, image: np.ndarray, detection: Detection) -> Landmarks:
        if detection.keypoint_schema != "yunet5":
            raise ValueError(f"FaceMeshModel needs yunet5 keypoints, got {detection.keypoint_schema!r}")
        eye_r, eye_l = detection.keypoints[:2].astype(np.float64)
        dx, dy = eye_l - eye_r
        crop = crop_square(
            image, detection.box, scale=self.crop_scale, center_shift_y=self.crop_shift_y,
            roll_deg=float(np.degrees(np.arctan2(dy, dx))), output_size=INPUT_SIZE,
        )

        tensor = crop.image[None].astype(np.float32) / 255
        # The third output is not used: its meaning is undocumented and it does not separate faces from background.
        points, face_logit, _ = self._session.run(None, {self._input_name: tensor})
        logit = float(face_logit.item())
        if logit <= self.min_face_logit:
            raise NoFaceError(f"no face in the crop (logit {logit:.1f})")

        in_crop = points.reshape(-1, 3)  # crop pixels; z is relative depth
        crop_px = np.sqrt(np.linalg.det(crop.inverse[:, :2]))
        return Landmarks(
            points=apply_affine(crop.inverse, in_crop[:, :2]).astype(np.float32), schema=self.schema, crop=crop,
            depth=(in_crop[:, 2] * crop_px).astype(np.float32),
        )
