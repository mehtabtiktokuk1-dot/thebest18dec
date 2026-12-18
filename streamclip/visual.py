"""One streaming analysis pass over a clip window: shot cuts, coarse motion grids, flashes, cam-region motion and
face detections (with mouth thumbnails for active-speaker detection).  Frames are decoded once at low resolution
and processed on the fly - nothing is kept in memory except small per-sample features."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .faces import Face, detect_faces, make_thumb
from .media import Source, decode_frames
from .util import clamp, log, robust_z, smooth, squash, warn

GW, GH = 16, 9


@dataclass
class VisualAnalysis:
    fps: float
    t0: float                                   # absolute source time of sample 0
    src_w: int
    src_h: int
    times: np.ndarray                           # sample times relative to t0
    faces: list                                 # per sample: [Face] in SOURCE pixels
    cuts_t: list                                # shot changes (s, relative to t0)
    motion_grid: np.ndarray                     # (n, GH, GW) block-mean abs frame difference (0..255)
    motion_total: np.ndarray                    # (n,) mean abs difference
    flash: np.ndarray                           # (n,) brightness jump
    cam_motion: np.ndarray = None               # (n,) motion inside the facecam rect (or None)
    n: int = 0

    @property
    def duration(self):
        return float(self.times[-1] + 1 / self.fps) if self.n else 0.0

    def slice(self, a, b):
        """Sub-analysis for relative times [a, b)."""
        i0, i1 = max(0, int(a * self.fps)), min(self.n, int(np.ceil(b * self.fps)))
        out = VisualAnalysis(self.fps, self.t0 + a, self.src_w, self.src_h, self.times[i0:i1] - a, self.faces[i0:i1],
                             [c - a for c in self.cuts_t if a < c < b], self.motion_grid[i0:i1],
                             self.motion_total[i0:i1], self.flash[i0:i1],
                             None if self.cam_motion is None else self.cam_motion[i0:i1], max(0, i1 - i0))
        return out


def analyze_clip(src: Source, t0, dur, cam_rect=None, need_faces=True, fps=6, face_region=None, models_dir=None,
                 face_detector="ensemble"):

    """Stream [t0, t0+dur] (absolute s) at `fps` and extract features.

    cam_rect     normalised (x0,y0,x1,y1) of the facecam overlay (motion inside it is tracked separately)
    face_region  normalised rect to restrict face detection to (e.g. the facecam); None = whole frame
    """
    import cv2
    sw, sh, _ = src.dims
    aw = 960 if need_faces else 480
    ah = max(2, int(round(sh * aw / sw / 2) * 2))
    sx, sy = sw / aw, sh / ah
    faces, grids, totals, flashes, cam_mot = [], [], [], [], []
    cuts, prev_small, prev_hist, prev_lum = [], None, None, None
    cr = None
    if cam_rect:
        cr = (int(cam_rect[0] * 96), int(cam_rect[1] * 54), max(int(cam_rect[0] * 96) + 2, int(cam_rect[2] * 96)),
              max(int(cam_rect[1] * 54) + 2, int(cam_rect[3] * 54)))
    n = 0
    for fr in decode_frames(src, t0, dur, fps=fps, size=(aw, ah), flags="area"):
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
        hist = cv2.calcHist([cv2.resize(gray, (160, 90))], [0], None, [32], [0, 256]).ravel()
        hist /= hist.sum() + 1e-9
        lum = float(small.mean())
        if prev_small is None:
            diff = np.zeros_like(small)
            flash = 0.0
        else:
            diff = np.abs(small - prev_small)
            flash = abs(lum - prev_lum)
            corr = float(np.minimum(hist, prev_hist).sum())                  # histogram intersection
            if diff.mean() > 30 and corr < 0.55:
                cuts.append(n / fps)
        grids.append(cv2.resize(diff, (GW, GH), interpolation=cv2.INTER_AREA))
        totals.append(float(diff.mean()))
        flashes.append(flash)
        if cr:
            cam_mot.append(float(diff[cr[1]:cr[3], cr[0]:cr[2]].mean()))
        if need_faces:
            region = face_region
            if region:
                x0, y0 = int(region[0] * aw), int(region[1] * ah)
                x1, y1 = int(region[2] * aw), int(region[3] * ah)
                pad_x, pad_y = int(0.15 * (x1 - x0)), int(0.15 * (y1 - y0))
                x0, y0, x1, y1 = max(0, x0 - pad_x), max(0, y0 - pad_y), min(aw, x1 + pad_x), min(ah, y1 + pad_y)
                crop = fr[y0:y1, x0:x1]
                dets = []
                if crop.size:
                    up = min(3.0, max(1.0, 360.0 / crop.shape[1]))          # small crops: upscale so faces are detectable
                    if up > 1.05:
                        crop = cv2.resize(crop, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
                    dets = [(x / up + x0, y / up + y0, w / up, h / up, s) for (x, y, w, h, s) in detect_faces(crop, models_dir, backend=face_detector)]
            else:
                dets = detect_faces(fr, models_dir, backend=face_detector)
            fs = []
            for (x, y, w, h, s) in dets:
                if w < 0.02 * aw or h < 0.02 * ah:
                    continue
                fs.append(Face(x * sx, y * sy, w * sx, h * sy, s, make_thumb(gray, (x, y, w, h))))
            faces.append(fs)
        else:
            faces.append([])
        prev_small, prev_hist, prev_lum = small, hist, lum
        n += 1
    if n == 0:
        raise RuntimeError("visual analysis got no frames")
    return VisualAnalysis(fps, t0, sw, sh, np.arange(n) / fps, faces, cuts, np.stack(grids), np.array(totals),
                          np.array(flashes), np.array(cam_mot) if cr else None, n)


def visual_hype(va: VisualAnalysis) -> float:
    """0..1 visual intensity of a window: motion bursts, flashes, quick cuts, big cam-region movement."""
    if va.n < 4:
        return 0.0
    m = va.motion_total[1:]
    base = np.median(m) + 1.0
    burst = float(squash(max(0.0, (np.percentile(m, 95) / base - 1.0)) / 2.5))
    flash = float(squash(np.percentile(va.flash[1:], 95) / 6.0))
    cutr = float(squash(len(va.cuts_t) / max(1.0, va.duration) * 4.0))
    cam = 0.0
    if va.cam_motion is not None and len(va.cam_motion) > 4:
        cm = va.cam_motion[1:]
        cam = float(squash(max(0.0, np.percentile(cm, 90) / (np.median(cm) + 1.0) - 1.0) / 3.0))
    lvl = float(squash(float(np.mean(m)) / 12.0))
    return float(clamp(0.35 * burst + 0.25 * lvl + 0.15 * flash + 0.1 * cutr + 0.15 * cam, 0, 1))


def attention_points(va: VisualAnalysis, exclude=(), center=(0.5, 0.5), strength=1.0):
    """Per-sample action centre (x, y in 0..1) from the motion grids, ignoring excluded rects (facecam etc.) and
    the global component (camera motion); falls back to `center` when little is moving."""
    g = va.motion_grid.astype(np.float64).copy()
    xs = (np.arange(GW) + 0.5) / GW
    ys = (np.arange(GH) + 0.5) / GH
    for (x0, y0, x1, y1) in exclude:
        mx = (xs >= x0) & (xs <= x1)
        my = (ys >= y0) & (ys <= y1)
        g[:, my[:, None] & mx[None, :]] = 0.0
    g = g - np.median(g.reshape(len(g), -1), axis=1)[:, None, None]
    g = np.maximum(g, 0)
    # temporal smoothing over +-0.5 s so the point does not twitch
    k = max(1, int(va.fps))
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    gs = np.stack([np.convolve(np.pad(g[:, j, i], (k, k), mode="edge"), ker, mode="valid")
                   for j in range(GH) for i in range(GW)], 1).reshape(len(g), GH, GW)
    e = gs.sum((1, 2)) + 1e-9
    px = (gs * xs[None, None, :]).sum((1, 2)) / e
    py = (gs * ys[None, :, None]).sum((1, 2)) / e
    conf = squash(e / (np.median(e) + 1.0) / 3.0) * strength
    conf = np.clip(conf * 1.3, 0, 1)
    cx = conf * px + (1 - conf) * center[0]
    cy = conf * py + (1 - conf) * center[1]
    return np.stack([cx, cy], 1)
