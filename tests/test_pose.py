import numpy as np
import pytest

from facemeasure.pose import estimate_pose
from facemeasure.structures import Landmarks

from face3d import face


@pytest.mark.parametrize("yaw, pitch, roll", [
    (0, 0, 0), (12, 0, 0), (-25, 0, 0), (0, 15, 0), (0, -15, 0), (0, 0, 30), (0, 0, -40), (10, 0, 35), (0, 12, -20),
])
def test_recovers_known_rotation(yaw, pitch, roll):
    pose = estimate_pose(face(yaw, pitch, roll)[1])
    assert (pose.yaw, pose.pitch, pose.roll) == pytest.approx((yaw, pitch, roll), abs=0.1)


def test_signs():
    points = face(yaw=20)[1]
    left_eye, right_eye = 263, 33
    assert points.depth[left_eye] > points.depth[right_eye]  # turned to the subject's left: that side is farther
    points = face(pitch=20)[1]
    chin, forehead = 152, 10
    assert points.depth[chin] < points.depth[forehead]  # chin up: the chin comes closer


def test_needs_depth():
    with pytest.raises(ValueError, match="depth"):
        estimate_pose(Landmarks(np.zeros((478, 2), np.float32), "facemesh478"))
