"""Faces: detection (YuNet, Haar fallback), facecam-overlay finder, multi-face tracking and active-speaker choice.

Coordinates: detections are pixels of the frame they were found in.  Facecam rectangles are stored normalised
(x0, y0, x1, y1 as 0..1 fractions of the full frame) so they survive resolution changes.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .util import ROOT, clamp, even, iou, log, warn

_YUNET_URLS = [
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
]
_lock = threading.Lock()
_yunet = {"det": None, "tried": False}
_haar = {"det": None}
_mediapipe = {"det": None, "tried": False}

_MEDIAPIPE_MODEL_URLS = [
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task",
]


@dataclass
class Face:
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0
    thumb: np.ndarray = field(default=None, repr=False)       # small gray crop of the lower face (mouth motion)

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2

    @property
    def box(self):
        return (self.x, self.y, self.w, self.h)


# --------------------------------------------------------------------------- detectors
def _get_yunet(models_dir=None):
    if _yunet["det"] is not None or _yunet["tried"]:
        return _yunet["det"]
    _yunet["tried"] = True
    try:
        import cv2
        d = Path(models_dir or os.getenv("MODELS_DIR", "models"))
        d.mkdir(parents=True, exist_ok=True)
        f = d / "yunet.onnx"
        bundled = ROOT / "models" / "yunet.onnx"                 # shipped with the tool (232 KB, MIT licence)
        if (not f.exists() or f.stat().st_size < 10000) and bundled.exists() and bundled.stat().st_size > 10000:
            f = bundled
        if not f.exists() or f.stat().st_size < 10000:
            import requests
            for u in _YUNET_URLS:
                try:
                    r = requests.get(u, timeout=40)
                    if r.ok and len(r.content) > 10000:
                        f.write_bytes(r.content)
                        break
                except Exception:
                    continue
        if not f.exists():
            raise RuntimeError("model download failed")
        mk = getattr(cv2, "FaceDetectorYN", None)
        mk = mk.create if mk is not None and hasattr(mk, "create") else cv2.FaceDetectorYN_create
        _yunet["det"] = mk(str(f), "", (320, 320), 0.65, 0.3, 50)
        log("face detector: YuNet")
    except Exception as e:
        log("YuNet unavailable, falling back to Haar cascades:", str(e)[:100])
    return _yunet["det"]


def _get_mediapipe(models_dir=None):
    """Lazy MediaPipe Face Landmarker. It supplies a second face detector plus dense landmarks."""
    if _mediapipe["det"] is not None or _mediapipe["tried"]:
        return _mediapipe["det"]
    _mediapipe["tried"] = True
    try:
        import cv2
        import mediapipe as mp
        d = Path(models_dir or os.getenv("MODELS_DIR", "models"))
        d.mkdir(parents=True, exist_ok=True)
        model = d / "face_landmarker.task"
        bundled = ROOT / "models" / "face_landmarker.task"
        if (not model.exists() or model.stat().st_size < 500_000) and bundled.exists() and bundled.stat().st_size > 500_000:
            model = bundled
        if not model.exists() or model.stat().st_size < 500_000:
            import requests
            last = None
            for url in _MEDIAPIPE_MODEL_URLS:
                try:
                    r = requests.get(url, timeout=60)
                    r.raise_for_status()
                    if len(r.content) < 500_000:
                        raise RuntimeError("downloaded MediaPipe model is unexpectedly small")
                    tmp = model.with_suffix(".task.download")
                    tmp.write_bytes(r.content)
                    tmp.replace(model)
                    break
                except Exception as exc:
                    last = exc
            if not model.exists() or model.stat().st_size < 500_000:
                raise RuntimeError(f"MediaPipe model download failed: {last}")
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=12,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            min_tracking_confidence=0.35,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        _mediapipe["det"] = vision.FaceLandmarker.create_from_options(options)
        log("face detector: MediaPipe Face Landmarker ready (dense landmarks)")
    except Exception as e:
        log("MediaPipe unavailable; YuNet remains active:", str(e)[:140])
    return _mediapipe["det"]


def _mediapipe_detect(img, models_dir=None):
    """Convert MediaPipe facial landmarks into face boxes in source-image pixels."""
    det = _get_mediapipe(models_dir)
    if det is None:
        return []
    try:
        import cv2
        import mediapipe as mp
        H, W = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = det.detect(mp_img)
        out = []
        for landmarks in (getattr(result, "face_landmarks", None) or []):
            if not landmarks:
                continue
            xs = np.asarray([float(p.x) * W for p in landmarks], dtype=np.float32)
            ys = np.asarray([float(p.y) * H for p in landmarks], dtype=np.float32)
            x0, x1 = float(xs.min()), float(xs.max())
            y0, y1 = float(ys.min()), float(ys.max())
            fw, fh = max(1.0, x1 - x0), max(1.0, y1 - y0)
            # Landmarks hug the face rather than hair. Expand for more natural headroom.
            x0 -= 0.10 * fw
            x1 += 0.10 * fw
            y0 -= 0.18 * fh
            y1 += 0.12 * fh
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(float(W), x1), min(float(H), y1)
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                out.append((x0, y0, x1 - x0, y1 - y0, 0.78))
        return out
    except Exception as e:
        warn("MediaPipe face inference failed:", str(e)[:100])
        return []


def _fuse_detections(primary, secondary):
    """Merge duplicate YuNet/MediaPipe boxes while keeping the wider head-safe rectangle."""
    rows = sorted(list(primary) + list(secondary), key=lambda r: float(r[4]), reverse=True)
    out = []
    for x, y, w, h, score in rows:
        candidate = (float(x), float(y), float(w), float(h))
        match = None
        for i, old in enumerate(out):
            ov = iou(candidate, old[:4])
            dist = np.hypot((x + w / 2) - (old[0] + old[2] / 2),
                            (y + h / 2) - (old[1] + old[3] / 2))
            if ov >= 0.28 or dist <= 0.22 * max(w, h, old[2], old[3]):
                match = i
                break
        if match is None:
            out.append([candidate[0], candidate[1], candidate[2], candidate[3], float(score)])
        else:
            old = out[match]
            x0, y0 = min(old[0], x), min(old[1], y)
            x1, y1 = max(old[0] + old[2], x + w), max(old[1] + old[3], y + h)
            old[:] = [x0, y0, x1 - x0, y1 - y0, max(old[4], float(score))]
    return [tuple(r) for r in out]

def _haar_detect(img):
    import cv2
    if _haar["det"] is None:
        root = Path(getattr(getattr(cv2, "data", None), "haarcascades", "") or "/nonexistent")
        dets = []
        for name in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
            xml = root / name
            if xml.exists():
                dets.append(cv2.CascadeClassifier(str(xml)))
        _haar["det"] = dets
    H, W = img.shape[:2]
    scale = 1.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if W > 960:
        scale = 960 / W
        gray = cv2.resize(gray, (960, int(H * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)
    out = []
    ms = max(24, int(0.035 * gray.shape[1]))
    for det in _haar["det"]:
        for (x, y, w, h) in det.detectMultiScale(gray, 1.1, 5, minSize=(ms, ms)):
            out.append((x / scale, y / scale, w / scale, h / scale, 0.6))
        if out:
            break
    return out


def detect_faces(img, models_dir=None, backend="ensemble"):
    """-> [(x, y, w, h, score)] in pixels. `ensemble` fuses YuNet with MediaPipe landmarks."""
    with _lock:
        backend = str(backend or "ensemble").lower()
        yunet_out = []
        mp_out = []
        if backend in ("ensemble", "yunet"):
            det = _get_yunet(models_dir)
            if det is not None:
                try:
                    H, W = img.shape[:2]
                    det.setInputSize((W, H))
                    _, f = det.detect(img)
                    yunet_out = [] if f is None else [
                        (float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[-1])) for r in f
                    ]
                except Exception as e:
                    warn("YuNet detect failed:", str(e)[:80])
        if backend in ("ensemble", "mediapipe"):
            mp_out = _mediapipe_detect(img, models_dir)
        if backend == "yunet":
            out = yunet_out
        elif backend == "mediapipe":
            out = mp_out
        else:
            out = _fuse_detections(yunet_out, mp_out)
        if out:
            return out
        # Keep a reliable no-network fallback if either neural detector is unavailable.
        try:
            return _haar_detect(img)
        except Exception as e:
            warn("face detection unavailable:", str(e)[:100])
            return []


def make_thumb(gray, box):
    """Tiny crop of the lower 45 % of a face (where the mouth is) for motion comparison."""
    import cv2
    x, y, w, h = box
    H, W = gray.shape[:2]
    x0, x1 = int(clamp(x + 0.15 * w, 0, W - 1)), int(clamp(x + 0.85 * w, 1, W))
    y0, y1 = int(clamp(y + 0.55 * h, 0, H - 1)), int(clamp(y + 1.0 * h, 1, H))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return cv2.resize(gray[y0:y1, x0:x1], (24, 12), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- facecam overlay finder
def _refine_rect(gray, rect, snapped):
    """Snap cam borders to strong static edges (temporal-median image). rect = (x0,y0,x1,y1) px."""
    H, W = gray.shape
    x0, y0, x1, y1 = rect
    cw, ch = x1 - x0, y1 - y0
    gx, gy = np.abs(np.diff(gray, axis=1)), np.abs(np.diff(gray, axis=0))
    ys = slice(max(0, int(y0 + 0.15 * ch)), min(H - 1, int(y1 - 0.15 * ch)))
    xs = slice(max(0, int(x0 + 0.15 * cw)), min(W - 1, int(x1 - 0.15 * cw)))
    colp, rowp = gx[ys, :].mean(axis=0), gy[:, xs].mean(axis=1)

    def best(p, lo, hi):
        lo, hi = max(0, int(lo)), min(len(p) - 1, int(hi))
        if hi - lo < 6:
            return None
        seg = p[lo:hi + 1]
        i = int(np.argmax(seg))
        return lo + i if seg[i] > 1.8 * np.median(seg) + 3 else None

    nx0 = None if snapped[0] else best(colp, x0 - 0.3 * cw, x0 + 0.3 * cw)
    nx1 = None if snapped[2] else best(colp, x1 - 0.3 * cw, x1 + 0.3 * cw)
    ny0 = None if snapped[1] else best(rowp, y0 - 0.3 * ch, y0 + 0.3 * ch)
    ny1 = None if snapped[3] else best(rowp, y1 - 0.3 * ch, y1 + 0.3 * ch)
    r = (nx0 if nx0 is not None else x0, ny0 if ny0 is not None else y0,
         nx1 if nx1 is not None else x1, ny1 if ny1 is not None else y1)
    w2, h2 = r[2] - r[0], r[3] - r[1]
    if not (0.7 * cw <= w2 <= 1.45 * cw and 0.7 * ch <= h2 <= 1.45 * ch and 1.0 <= w2 / max(h2, 1) <= 2.3):
        return rect
    return r


def estimate_cam_rect(face, W, H, gray=None):
    """face = (x,y,w,h) px of the streamer's face -> facecam rectangle (px). Webcam assumed ~16:9, flush to a border if close."""
    fx, fy, fw, fh = face
    cam_h = fh / 0.55
    cam_w = cam_h * 16 / 9
    cx, cy = fx + fw / 2, fy + fh / 2 + 0.04 * cam_h
    x0, y0, x1, y1 = cx - cam_w / 2, cy - cam_h / 2, cx + cam_w / 2, cy + cam_h / 2
    raw = (max(0, x0), max(0, y0), min(W, x1), min(H, y1))
    r = list(raw)
    if gray is not None:
        try:
            r = list(_refine_rect(gray, raw, [False] * 4))
        except Exception as e:
            log("cam refine skipped:", str(e)[:80])
    # an edge that could not be located on a real border but lies near the frame edge is assumed flush with it
    near = (x0 < 0.04 * W, y0 < 0.04 * H, x1 > 0.96 * W, y1 > 0.96 * H)
    flush = (0, 0, W, H)
    for k in range(4):
        if r[k] == raw[k] and near[k]:
            r[k] = flush[k]
    x0, y0, x1, y1 = r
    x0, y0 = min(x0, fx - 0.08 * fw), min(y0, fy - 0.1 * fh)           # never cut the face
    x1, y1 = max(x1, fx + 1.08 * fw), max(y1, fy + 1.1 * fh)
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def detect_facecam(frames, models_dir=None, backend="ensemble"):
    """Find the webcam overlay: a small face that stays in the same place across many frames."""
    import cv2
    if len(frames) < 3:
        return None
    H, W = frames[0].shape[:2]
    hits = []
    for im in frames:
        for (x, y, w, h, sc) in detect_faces(im, models_dir, backend=backend):
            if not (0.025 <= w / W <= 0.32):
                continue
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            if min(cx, 1 - cx) > 0.34 and min(cy, 1 - cy) > 0.34:        # centre of the screen = game, not a cam
                continue
            hits.append((cx, cy, x, y, w, h, sc))
    if not hits:
        return None
    best = []
    for a in hits:
        grp = [b for b in hits if abs(b[0] - a[0]) < 0.05 and abs(b[1] - a[1]) < 0.06]
        if len(grp) > len(best):
            best = grp
    if len(best) < max(3, 0.4 * len(frames)):
        return None
    face = tuple(float(np.median([b[i] for b in best])) for i in (2, 3, 4, 5))
    gray = np.median(np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]), axis=0).astype(np.float32)
    x0, y0, x1, y1 = estimate_cam_rect(face, W, H, gray)
    return {"rect": (x0 / W, y0 / H, x1 / W, y1 / H), "face": ((face[0] + face[2] / 2) / W, (face[1] + face[3] / 2) / H),
            "face_w": face[2] / W, "hits": len(best), "frames": len(frames), "auto": True}


def manual_cam(corner, size_pct, vw, vh):
    w = size_pct / 100.0
    h = min(0.6, w * 9 / 16 * vw / vh)
    x0 = 0.0 if "left" in corner else 1 - w
    y0 = 0.0 if "top" in corner else 1 - h
    return {"rect": (x0, y0, x0 + w, y0 + h), "face": None, "hits": 0, "auto": False}


def parse_cam_rect(s):
    """'x,y,w,h' fractions of the frame -> cam dict (None if empty/invalid)."""
    if not s or not str(s).strip():
        return None
    try:
        x, y, w, h = [float(v) for v in str(s).replace(";", ",").split(",")]
        if not (0 <= x < 1 and 0 <= y < 1 and 0.03 < w <= 1 and 0.03 < h <= 1):
            raise ValueError
        return {"rect": (x, y, min(1.0, x + w), min(1.0, y + h)), "face": None, "hits": 0, "auto": False}
    except Exception:
        warn(f"cam_rect '{s}' is not 'x,y,w,h' as 0..1 fractions - ignoring")
        return None


def rect_px(rect, W, H):
    return (even(rect[0] * W), even(rect[1] * H), even(rect[2] * W), even(rect[3] * H))


# --------------------------------------------------------------------------- tracking
@dataclass
class Track:
    id: int
    obs: list = field(default_factory=list)       # [(sample_index, Face)]

    @property
    def n(self):
        return len(self.obs)

    def last(self):
        return self.obs[-1]


def build_tracks(dets, max_gap=9, min_obs=3):
    """Associate per-sample face lists into tracks (greedy IoU / centre-distance). dets: list[list[Face]]."""
    tracks, done = [], []
    for i, faces in enumerate(dets):
        free = list(range(len(faces)))
        for tr in [t for t in tracks if i - t.last()[0] <= max_gap]:
            li, lf = tr.last()
            best, bj = 0.0, None
            for j in free:
                f = faces[j]
                ov = iou(lf.box, f.box)
                dist = np.hypot(lf.cx - f.cx, lf.cy - f.cy) / max(lf.w, f.w, 1)
                s = ov if ov > 0.1 else (0.1 if dist < 0.7 else 0.0)
                if s > best:
                    best, bj = s, j
            if bj is not None:
                tr.obs.append((i, faces[bj]))
                free.remove(bj)
        for j in free:
            tracks.append(Track(id=len(tracks) + len(done), obs=[(i, faces[j])]))
        alive = []
        for t in tracks:
            (alive if i - t.last()[0] <= max_gap else done).append(t)
        tracks = alive
    allt = [t for t in done + tracks if t.n >= min_obs]
    for k, t in enumerate(sorted(allt, key=lambda t: -t.n)):
        t.id = k
    return sorted(allt, key=lambda t: t.id)


def track_series(track, n_samples, max_hold=9):
    """Per-sample (cx, cy, w, h) with linear interpolation inside the track's observations; NaN outside
    (extrapolated by holding the nearest value for up to `max_hold` samples)."""
    idx = np.array([i for i, _ in track.obs], dtype=np.float64)
    out = np.full((n_samples, 4), np.nan)
    if len(idx) == 0:
        return out
    vals = np.array([[f.cx, f.cy, f.w, f.h] for _, f in track.obs])
    xs = np.arange(n_samples)
    for k in range(4):
        out[:, k] = np.interp(xs, idx, vals[:, k], left=np.nan, right=np.nan)
    lo, hi = int(idx[0]), int(idx[-1])
    for i in range(max(0, lo - max_hold), lo):
        out[i] = vals[0]
    for i in range(hi + 1, min(n_samples, hi + 1 + max_hold)):
        out[i] = vals[-1]
    return out


def mouth_activity(track, n_samples):
    """Per-sample mouth-region motion for a track, normalised by its own median (so quiet/loud faces compare fairly)."""
    act = np.zeros(n_samples)
    prev = None
    for i, f in track.obs:
        th = f.thumb
        if th is not None and prev is not None and prev[1].shape == th.shape and i - prev[0] <= 2:
            act[i] = float(np.abs(th.astype(np.float32) - prev[1].astype(np.float32)).mean())
        prev = (i, th) if th is not None else prev
    vals = act[act > 0]
    if vals.size:
        act = act / (np.median(vals) + 1e-3)
    k = np.ones(5) / 5
    return np.convolve(act, k, mode="same")


def pick_speaker(tracks, activities, speech, fps, hold_s=2.5, ratio=1.4, confirm_s=0.8):
    """Active-speaker track id per sample. Switches only when another face is clearly more active for `confirm_s`
    AND the current speaker has been held for `hold_s` (prevents ping-pong).  speech: per-sample 0..1."""
    n = len(speech)
    if not tracks:
        return [-1] * n
    ids = [t.id for t in tracks]
    cur = ids[0]
    since, cand, cand_since = -10 ** 9, None, 0
    out = []
    hold, conf = int(hold_s * fps), max(1, int(confirm_s * fps))
    for i in range(n):
        if speech[i] > 0.25 and len(ids) > 1:
            scores = {t.id: (activities[t.id][i] if i < len(activities[t.id]) else 0.0) for t in tracks}
            top = max(scores, key=scores.get)
            if top != cur and scores[top] > ratio * max(scores.get(cur, 0.0), 0.2):
                if cand != top:
                    cand, cand_since = top, i
                if i - cand_since >= conf and i - since >= hold:
                    cur, since, cand = top, i, None
            else:
                cand = None
        out.append(cur)
    return out
