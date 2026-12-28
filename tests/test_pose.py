import numpy as np

from facerec.i18n import TEXT
from facerec.pose import STEPS, Enrollment, head_pose

# Simple 3-D face (x right, y down, z towards the camera), in millimetres.
FACE = np.array([[-32, 0, 0], [32, 0, 0], [0, 35, 30], [-25, 70, 5], [25, 70, 5]], float)


def kps(yaw=0, pitch=0):
    """Project the face turned by yaw degrees and raised by pitch degrees."""
    a, b = np.radians(yaw), np.radians(pitch)
    x, y, z = FACE.T
    y, z = y * np.cos(b) - z * np.sin(b), y * np.sin(b) + z * np.cos(b)
    x = x * np.cos(a) + z * np.sin(a)
    return np.stack([x, y], axis=1)


PERSON = np.eye(512, dtype=np.float32)[0]
OTHER = np.eye(512, dtype=np.float32)[1]


def test_pose_directions():
    yaw, pitch = head_pose(kps())
    assert abs(yaw) < 0.01
    assert head_pose(kps(yaw=25))[0] > 0.18 and head_pose(kps(yaw=-25))[0] < -0.18
    assert head_pose(kps(pitch=15))[1] < pitch < head_pose(kps(pitch=-15))[1]


def test_full_enrollment_either_mirroring():
    for side in (25, -25):
        e = Enrollment()
        for pose in (kps(), kps(yaw=side), kps(yaw=-side), kps(pitch=15), kps(pitch=-15)):
            assert e.add(pose, PERSON) is None
        assert e.step is None and len(e.embeddings) == 5


def test_rejects_wrong_pose_and_other_person():
    e = Enrollment()
    assert e.add(kps(yaw=25), PERSON) == "pose"
    e.add(kps(), PERSON)
    assert e.add(kps(), PERSON) == "pose"
    e.add(kps(yaw=25), PERSON)
    assert e.add(kps(yaw=25), PERSON) == "pose"  # same side twice
    assert e.add(kps(yaw=-25), OTHER) == "person"
    assert len(e.embeddings) == 2


def test_translations_complete():
    assert TEXT["en"].keys() == TEXT["de"].keys()
    assert all(step in TEXT["en"] for step in STEPS)
