import numpy as np
from streamclip import faces


def test_fuse_yunet_and_mediapipe_boxes_merges_duplicates():
    a = [(10, 10, 60, 70, 0.91)]
    b = [(13, 8, 61, 74, 0.78), (110, 10, 50, 65, 0.80)]
    got = faces._fuse_detections(a, b)
    assert len(got) == 2
    assert got[0][0] <= 10 and got[0][2] >= 60
    assert got[0][4] == 0.91


def test_detect_faces_ensemble_uses_both_detectors(monkeypatch):
    monkeypatch.setattr(faces, "_get_yunet", lambda models_dir=None: object())
    class FakeYuNet:
        def setInputSize(self, size):
            self.size = size
        def detect(self, img):
            return None, np.array([[10, 10, 60, 70, 0, 0, 0, 0, 0.95]], np.float32)
    monkeypatch.setattr(faces, "_get_yunet", lambda models_dir=None: FakeYuNet())
    monkeypatch.setattr(faces, "_mediapipe_detect", lambda img, models_dir=None: [(12, 9, 62, 72, 0.8)])
    out = faces.detect_faces(np.zeros((120, 120, 3), np.uint8), backend="ensemble")
    assert len(out) == 1 and abs(out[0][4] - 0.95) < 1e-6


def test_yunet_backend_does_not_require_mediapipe(monkeypatch):
    class FakeYuNet:
        def setInputSize(self, size): pass
        def detect(self, img):
            return None, np.array([[10, 10, 60, 70, 0, 0, 0, 0, 0.95]], np.float32)
    monkeypatch.setattr(faces, "_get_yunet", lambda models_dir=None: FakeYuNet())
    monkeypatch.setattr(faces, "_mediapipe_detect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not call")))
    out = faces.detect_faces(np.zeros((120, 120, 3), np.uint8), backend="yunet")
    assert len(out) == 1
