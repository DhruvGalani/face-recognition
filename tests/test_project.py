import numpy as np
import pytest

from evaluate import rates
from facerec.engine import FaceDB, FaceEngine, annotate, read_image


def vec(i):
    v = np.zeros(512, dtype=np.float32)
    v[i] = 1
    return v


def test_match_and_unknown(tmp_path):
    db = FaceDB(tmp_path / "f.npz")
    assert db.identify(vec(0))[0] == "Unknown"
    db.add("asha", vec(0))
    assert db.identify(vec(0))[0] == "asha"
    assert db.identify(vec(1))[0] == "Unknown"


def test_save_reload_delete(tmp_path):
    path = tmp_path / "f.npz"
    db = FaceDB(path)
    db.add("asha", vec(0))
    db.add("ravi", vec(1))
    assert FaceDB(path).people() == {"asha": 1, "ravi": 1}
    db.delete("asha")
    assert FaceDB(path).people() == {"ravi": 1}
    db.delete("ravi")
    assert FaceDB(path).identify(vec(1))[0] == "Unknown"


def test_rates():
    known = [("a", "a", 0.8), ("a", "b", 0.6), ("a", "a", 0.1)]
    fa, fr, wn = rates(known, [0.5, 0.1], 0.4)
    assert (fa, fr, wn) == (0.5, pytest.approx(1 / 3), pytest.approx(1 / 3))


def test_real_model():
    """Uses the sample group photo that ships with insightface."""
    import cv2
    from insightface.data import get_image

    image = get_image("t1")
    engine, db = FaceEngine(), FaceDB(path=None)
    faces = engine.detect(image)
    assert len(faces) > 1
    db.add("first", faces[0][1])

    again = read_image(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes())
    _, results = annotate(again, engine, db)
    assert [name for name, _ in results].count("first") == 1
    assert [name for name, _ in results].count("Unknown") == len(faces) - 1
