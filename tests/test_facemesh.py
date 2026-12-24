from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from facemeasure.components import build_detector, build_landmark_model
from facemeasure.config import PROJECT_ROOT, load_config
from facemeasure.geometry import apply_affine, crop_square
from facemeasure.landmarks import facemesh
from facemeasure.schemas import FACEMESH478_NAMES, resolve_landmarks
from facemeasure.selectors import largest_face
from facemeasure.structures import Detection

IMAGE = np.full((400, 600, 3), 255, dtype=np.uint8)
BOX = np.array([200, 100, 300, 220], dtype=np.float32)

COLUMBIA_IMAGE = PROJECT_ROOT / "data/raw/Columbia Gaze Data Set/0002/0002_2m_0P_0V_0H.jpg"


def detection(eye_r=(225, 150), eye_l=(275, 150)) -> Detection:
    keypoints = np.array([eye_r, eye_l, (250, 170), (230, 195), (270, 195)], dtype=np.float32)
    return Detection(box=BOX, score=1.0, keypoints=keypoints, keypoint_schema="yunet5")


@pytest.fixture
def make_model(monkeypatch, tmp_path):
    """Model around a fake session that puts every point at crop pixel (x, y); also returns the seen inputs."""
    def make(xy=(127.5, 127.5), logit=10.0):
        seen = []

        def run(_, inputs):
            seen.append(inputs["in"])
            points = np.tile(np.array([*xy, 0.0], dtype=np.float32), 478).reshape(1, 1, 1, 1434)
            return [points, np.full((1, 1, 1, 1), logit, np.float32), np.zeros((1, 1), np.float32)]

        session = SimpleNamespace(run=run, get_inputs=lambda: [SimpleNamespace(name="in")])
        monkeypatch.setattr(facemesh.ort, "InferenceSession", lambda *a, **k: session)
        path = tmp_path / "model.onnx"
        path.touch()
        return facemesh.FaceMeshModel(model_path=path), seen
    return make


def test_input_tensor_and_mapping_to_image(make_model):
    model, seen = make_model()
    result = model(IMAGE, detection())
    assert seen[0].shape == (1, 256, 256, 3) and seen[0].dtype == np.float32
    assert seen[0].max() == pytest.approx(1.0)
    # The crop centre is the box centre (250, 160) moved down by 5% of the box height.
    np.testing.assert_allclose(result.points[0], (250, 166), atol=1e-3)


def test_low_face_logit_raises(make_model):
    model, _ = make_model(logit=-1.0)
    with pytest.raises(RuntimeError, match="no face"):
        model(IMAGE, detection())


def test_needs_yunet_keypoints(make_model):
    model, _ = make_model()
    with pytest.raises(ValueError, match="yunet5"):
        model(IMAGE, Detection(box=BOX, score=1.0))


def test_missing_model_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        facemesh.FaceMeshModel(model_path=tmp_path / "absent.onnx")


@pytest.mark.parametrize("roll", [0.0, 20.0, -35.0])
def test_crop_roll_makes_eye_line_horizontal(roll):
    direction = np.array([np.cos(np.radians(roll)), np.sin(np.radians(roll))])
    eyes = np.array([250, 150]) + np.outer([-25, 25], direction)
    crop = crop_square(IMAGE, BOX, roll_deg=roll, center_shift_y=0.1)
    right, left = apply_affine(crop.matrix, eyes)
    assert left[0] > right[0]
    assert left[1] == pytest.approx(right[1])
    np.testing.assert_allclose(apply_affine(crop.inverse, [right, left]), eyes, atol=1e-6)


@pytest.mark.models
@pytest.mark.skipif(not (COLUMBIA_IMAGE.is_file() and facemesh.DEFAULT_MODEL_PATH.is_file()),
                    reason="needs the Columbia Gaze Data Set and the exported model")
def test_pupils_match_detector_eyes_on_real_image():
    config = load_config("columbia_facemesh")
    image = cv2.cvtColor(cv2.imread(str(COLUMBIA_IMAGE)), cv2.COLOR_BGR2RGB)
    face = largest_face(build_detector(config.detector)(image)).detection
    landmarks = build_landmark_model(config.landmark_model)(image, face)

    named = resolve_landmarks(landmarks.points, FACEMESH478_NAMES)
    eye_r, eye_l = face.keypoints[:2]
    tolerance = 0.15 * np.linalg.norm(eye_l - eye_r)
    assert np.linalg.norm(named["pupil_r"] - eye_r) < tolerance
    assert np.linalg.norm(named["pupil_l"] - eye_l) < tolerance

    along_eyes = ["eye_outer_r", "iris_temporal_r", "pupil_r", "iris_nasal_r", "eye_inner_r", "nose_bridge",
                  "eye_inner_l", "iris_nasal_l", "pupil_l", "iris_temporal_l", "eye_outer_l"]
    assert np.all(np.diff([named[n][0] for n in along_eyes]) > 0)
    down_face = ["eyelid_upper_r", "pupil_r", "eyelid_lower_r", "nose_tip", "mouth_corner_r", "chin"]
    assert np.all(np.diff([named[n][1] for n in down_face]) > 0)
