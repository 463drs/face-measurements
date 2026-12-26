import cv2
import numpy as np
import pytest

from facemeasure import build_detector, build_landmark_model, build_selector, load_config, measure_pd
from facemeasure.config import PROJECT_ROOT
from facemeasure.landmarks import NoFaceError
from facemeasure.landmarks.facemesh import DEFAULT_MODEL_PATH
from facemeasure.pipeline import PdLimits, PdResult, RejectReason, pd_from_landmarks
from facemeasure.selectors import largest_face
from facemeasure.structures import Detection

from face3d import PD_MM, face

COLUMBIA = PROJECT_ROOT / "data/raw/Columbia Gaze Data Set/0002"
DETECTION = Detection(box=np.array([0, 0, 10, 10], np.float32), score=1.0)


@pytest.mark.parametrize("kwargs", [
    {}, {"yaw": 9}, {"yaw": -9}, {"pitch": 15}, {"roll": 20}, {"px_per_mm": 3.0}, {"pd_mm": 55.0}, {"pd_mm": 74.0},
])
def test_recovers_known_pd(kwargs):
    result = pd_from_landmarks(*face(**kwargs))
    assert result.reject_reason is None, result.detail
    assert result.pd_mm == pytest.approx(kwargs.get("pd_mm", PD_MM), rel=0.01)


def test_yaw_is_corrected_beyond_the_default_limit():
    result = pd_from_landmarks(*face(yaw=25), PdLimits(max_yaw_deg=30))
    assert result.pd_mm == pytest.approx(PD_MM, rel=0.01)


@pytest.mark.parametrize("kwargs, reason, detail", [
    ({"yaw": 11}, RejectReason.HEAD_POSE, "yaw"),
    ({"yaw": -11}, RejectReason.HEAD_POSE, "yaw"),
    ({"pitch": 30}, RejectReason.HEAD_POSE, "pitch"),
    ({"roll": -50}, RejectReason.HEAD_POSE, "roll"),
    ({"px_per_mm": 2.2}, RejectReason.IRIS_TOO_SMALL, "px"),
    ({"iris_mm": (11.7, 12.7)}, RejectReason.IRIS_MISMATCH, "differ"),
    ({"pd_mm": 45.0}, RejectReason.IMPLAUSIBLE_PD, "PD"),
    ({"pd_mm": 85.0}, RejectReason.IMPLAUSIBLE_PD, "PD"),
])
def test_rejects(kwargs, reason, detail):
    result = pd_from_landmarks(*face(**kwargs))
    assert (result.pd_mm, result.reject_reason) == (None, reason)
    assert detail in result.detail
    assert result.pose is not None


def test_rejects_when_iris_edge_is_missing():
    image, landmarks = face()
    result = pd_from_landmarks(np.full_like(image, 128), landmarks)
    assert result.reject_reason == RejectReason.IRIS_NOT_FOUND


def test_no_detection():
    result = measure_pd(face()[0], lambda image: [], largest_face, None)
    assert result.reject_reason == RejectReason.NO_FACE


def test_landmark_model_sees_no_face():
    def model(image, detection):
        raise NoFaceError("no face in the crop")

    result = measure_pd(face()[0], lambda image: [DETECTION], largest_face, model)
    assert result.reject_reason == RejectReason.NO_FACE


def test_other_errors_are_not_hidden():
    def model(image, detection):
        raise RuntimeError("broken runtime")

    with pytest.raises(RuntimeError, match="broken runtime"):
        measure_pd(face()[0], lambda image: [DETECTION], largest_face, model)


def test_result_is_either_pd_or_reason():
    with pytest.raises(ValueError):
        PdResult()
    with pytest.raises(ValueError):
        PdResult(pd_mm=63.0, reject_reason=RejectReason.NO_FACE)


@pytest.mark.models
@pytest.mark.skipif(not (COLUMBIA.is_dir() and DEFAULT_MODEL_PATH.is_file()),
                    reason="needs the Columbia Gaze Data Set and the exported model")
@pytest.mark.parametrize("head_pose, yaw_sign", [(0, 0), (30, 1), (-30, -1)])
def test_real_photos(head_pose, yaw_sign):
    config = load_config("columbia_facemesh")
    image = cv2.cvtColor(cv2.imread(str(COLUMBIA / f"0002_2m_{head_pose}P_0V_0H.jpg")), cv2.COLOR_BGR2RGB)
    result = measure_pd(image, build_detector(config.detector), build_selector(config.target_selector),
                        build_landmark_model(config.landmark_model))
    if yaw_sign:
        assert result.reject_reason == RejectReason.HEAD_POSE
        assert 15 < yaw_sign * result.pose.yaw < 40
    else:
        assert result.pd_mm == pytest.approx(67.6, rel=0.05)  # PD from the camera geometry
