"""Synthetic test media: a fake 'gameplay + webcam' stream and a two-person 'podcast'.

Used by `python clipper.py --mode selftest` and the test-suite so the whole pipeline (face-cam detection,
layouts, captions, audio, encode) can be exercised without downloading anything.  The face is a public-domain NASA
portrait shipped in assets/test/.
"""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

from .util import ASSETS

FACE_IMG = ASSETS / "test" / "astronaut.jpg"
FACE_BOX = (178, 63, 90, 113)           # x, y, w, h of the face inside astronaut.jpg


def _face_crop(aspect=16 / 9, flip=False, tint=None):
    import cv2
    im = cv2.imread(str(FACE_IMG))
    if im is None:
        raise RuntimeError(f"missing test image {FACE_IMG}")
    cw = 330
    ch = int(cw / aspect)
    fx, fy, fw, fh = FACE_BOX
    x0 = int(np.clip(fx + fw / 2 - cw / 2, 0, im.shape[1] - cw))
    y0 = int(np.clip(fy + fh / 2 - ch * 0.42, 0, im.shape[0] - ch))
    crop = im[y0:y0 + ch, x0:x0 + cw].copy()
    mouth = (fx + fw * 0.5 - x0, fy + fh * 0.80 - y0, fw * 0.22, fh * 0.07)      # cx, cy, rx, ry (px in crop)
    if flip:
        crop = crop[:, ::-1].copy()
        mouth = (cw - mouth[0], mouth[1], mouth[2], mouth[3])
    if tint is not None:
        crop = np.clip(crop.astype(np.float32) * np.array(tint, np.float32), 0, 255).astype(np.uint8)
    return crop, mouth


def _speaking(crop, mouth, open_amt):
    import cv2
    out = crop.copy()
    cx, cy, rx, ry = mouth
    ry2 = ry * (0.4 + 2.2 * open_amt)
    cv2.ellipse(out, (int(cx), int(cy)), (int(rx), max(1, int(ry2))), 0, 0, 360, (25, 20, 60), -1, cv2.LINE_AA)
    return out


def _rounded(img, r):
    import cv2
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(m, (0, r), (w, h - r), 255, -1)
    for c in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(m, c, r, 255, -1)
    return m


def speech_segments(dur, seed=1):
    rng = np.random.default_rng(seed)
    segs, t = [], 0.6
    while t < dur - 0.8:
        d = float(rng.uniform(1.4, 3.2))
        segs.append((t, min(dur - 0.3, t + d)))
        t += d + float(rng.uniform(0.35, 1.0))
    return segs


def make_audio(path, dur, sr=48000, seg_sets=None, burst_at=None, seed=0):
    """Speech-like harmonic bursts (syllable-modulated) + game ambience + one loud 'hype' burst."""
    rng = np.random.default_rng(seed)
    n = int(dur * sr)
    t = np.arange(n) / sr
    amb = 0.012 * rng.standard_normal(n).astype(np.float32)
    amb = np.convolve(amb, np.ones(40) / 40, "same") * 3
    x = amb.astype(np.float64)
    for k, segs in enumerate(seg_sets or []):
        f0 = 120 + 45 * k
        for (a, b) in segs:
            i0, i1 = int(a * sr), int(b * sr)
            tt = t[i0:i1]
            syll = 0.5 + 0.5 * np.sin(2 * np.pi * 4.2 * (tt - a) + k)
            vib = f0 * (1 + 0.04 * np.sin(2 * np.pi * 3 * tt))
            ph = 2 * np.pi * np.cumsum(vib) / sr
            sig = sum(np.sin(h * ph) / h for h in range(1, 9))
            env = np.minimum(1, np.minimum((tt - a) * 30, (b - tt) * 30))
            x[i0:i1] += 0.10 * sig * syll * env
    for b_at in ([] if burst_at is None else (burst_at if isinstance(burst_at, (list, tuple)) else [burst_at])):
        i0 = int(b_at * sr)
        L = int(1.4 * sr)
        tt = np.arange(L) / sr
        env = np.exp(-tt * 2.2) * np.minimum(1, tt * 80)
        noise = rng.standard_normal(L) * 0.5
        scream = np.sin(2 * np.pi * np.cumsum(600 + 900 * tt) / sr)
        x[i0:i0 + L] += (0.55 * noise + 0.5 * scream)[: max(0, n - i0)] * env[: max(0, n - i0)]
    x = np.clip(x, -0.98, 0.98)
    pcm = (x * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return segs


def _encoder(out, w, h, fps, wav):
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "pipe:0", "-i", str(wav), "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "17", "-colorspace", "bt709", "-color_primaries",
           "bt709", "-color_trc", "bt709", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
           str(out)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def make_game_video(path, dur=14.0, w=1280, h=720, fps=30, cam=True, corner="bottom-right", cam_w_frac=0.22,
                    burst_at=None, work=None, seed=0):
    """Fake FPS gameplay (moving targets, HUD, crosshair) + webcam overlay with a speaking face.
    Returns metadata {cam_rect (normalised), segs, burst_at, w, h, fps, dur}."""
    import cv2
    work = Path(work or Path(path).parent)
    burst_at = dur * 0.62 if burst_at is None else burst_at
    bursts = list(burst_at) if isinstance(burst_at, (list, tuple)) else [burst_at]
    segs = speech_segments(dur, seed + 3)
    wav = work / f"{Path(path).stem}.wav"
    make_audio(wav, dur, seg_sets=[segs], burst_at=burst_at, seed=seed)
    crop, mouth = _face_crop()
    cwid = int(w * cam_w_frac)
    chei = int(cwid * crop.shape[0] / crop.shape[1])
    margin = int(0.012 * w)
    cx0 = margin if "left" in corner else w - cwid - margin
    cy0 = margin if "top" in corner else h - chei - margin
    border = 3
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([
        (60 + 40 * np.sin(xx / 170.0) + 20 * np.sin(yy / 90.0)),
        (80 + 35 * np.sin(xx / 120.0 + 1) + 25 * np.cos(yy / 140.0)),
        (110 + 30 * np.cos(xx / 200.0) + 20 * np.sin(yy / 70.0 + 2)),
    ], -1).astype(np.float32)
    tex = cv2.GaussianBlur(rng.standard_normal((h, w, 3)).astype(np.float32), (0, 0), 1.5) * 12
    enemies = [dict(x=rng.uniform(0.15, 0.85) * w, y=rng.uniform(0.25, 0.8) * h, vx=rng.uniform(-90, 90),
                    vy=rng.uniform(-50, 50), r=int(rng.uniform(16, 30)),
                    col=tuple(int(c) for c in rng.uniform(60, 255, 3))) for _ in range(6)]
    enc = _encoder(path, w, h, fps, wav)
    n = int(dur * fps)
    mouth_phase = 0.0
    try:
        for i in range(n):
            t = i / fps
            sx = t * 60
            frame = np.clip(np.roll(base, int(sx), axis=1) + tex, 0, 255).astype(np.uint8)
            frame = np.ascontiguousarray(frame)
            near_b = [b_ for b_ in bursts if abs(t - b_) < 1.0]
            near_burst = bool(near_b)
            burst_t = near_b[0] if near_b else -99.0
            for e in enemies:
                spd = 1.0 + (5.0 if near_burst else 0.0)
                e["x"] += e["vx"] * spd / fps
                e["y"] += e["vy"] * spd / fps
                if not 0.1 * w < e["x"] < 0.9 * w:
                    e["vx"] *= -1
                if not 0.2 * h < e["y"] < 0.85 * h:
                    e["vy"] *= -1
                cv2.circle(frame, (int(e["x"]), int(e["y"])), e["r"], e["col"], -1, cv2.LINE_AA)
                cv2.circle(frame, (int(e["x"]), int(e["y"])), e["r"], (0, 0, 0), 2, cv2.LINE_AA)
            if near_burst and 0 <= t - burst_t < 0.5:
                rr = int(40 + 600 * (t - burst_t))
                cv2.circle(frame, (int(0.55 * w), int(0.5 * h)), rr, (255, 255, 255), 8, cv2.LINE_AA)
                if t - burst_t < 0.1:
                    frame = cv2.addWeighted(frame, 0.4, np.full_like(frame, 255), 0.6, 0)
            # crosshair + HUD
            c = (w // 2, h // 2)
            cv2.line(frame, (c[0] - 14, c[1]), (c[0] + 14, c[1]), (255, 255, 255), 2)
            cv2.line(frame, (c[0], c[1] - 14), (c[0], c[1] + 14), (255, 255, 255), 2)
            cv2.rectangle(frame, (int(0.02 * w), int(0.04 * h)), (int(0.16 * w), int(0.26 * h)), (20, 20, 20), -1)
            cv2.rectangle(frame, (int(0.02 * w), int(0.04 * h)), (int(0.16 * w), int(0.26 * h)), (230, 230, 230), 2)
            cv2.rectangle(frame, (int(0.03 * w), int(0.90 * h)), (int(0.22 * w), int(0.935 * h)), (40, 40, 220), -1)
            cv2.putText(frame, f"SCORE {1200 + i // 3}", (int(0.78 * w), int(0.07 * h)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 255, 255), 2, cv2.LINE_AA)
            if cam:
                active = any(a <= t <= b for a, b in segs)
                mouth_phase += (0.5 + 0.5 * np.sin(2 * np.pi * 4.2 * t)) if active else 0.0
                op = (0.5 + 0.5 * np.sin(2 * np.pi * 4.2 * t)) if active else 0.0
                face = _speaking(crop, mouth, op)
                sway = int(6 * np.sin(2 * np.pi * 0.35 * t))                      # the streamer moves a little
                M = np.float32([[1, 0, sway], [0, 1, int(2 * np.sin(2 * np.pi * 0.5 * t))]])
                face = cv2.warpAffine(face, M, (face.shape[1], face.shape[0]), borderMode=cv2.BORDER_REFLECT)
                face = cv2.resize(face, (cwid, chei), interpolation=cv2.INTER_AREA)
                cv2.rectangle(frame, (cx0 - border, cy0 - border), (cx0 + cwid + border, cy0 + chei + border),
                              (255, 140, 40), -1)
                frame[cy0:cy0 + chei, cx0:cx0 + cwid] = face
            enc.stdin.write(frame.tobytes())
    finally:
        enc.stdin.close()
        enc.wait()
    meta = dict(w=w, h=h, fps=fps, dur=dur, burst_at=burst_at, segs=segs,
                cam_rect=(cx0 / w, cy0 / h, (cx0 + cwid) / w, (cy0 + chei) / h) if cam else None)
    return meta


def make_podcast_video(path, dur=14.0, w=1280, h=720, fps=30, work=None, seed=0):
    """Two people side by side taking turns to speak (mouth motion + voice)."""
    import cv2
    work = Path(work or Path(path).parent)
    rng = np.random.default_rng(seed)
    segs_all = speech_segments(dur, seed + 5)
    a_segs, b_segs = segs_all[0::2], segs_all[1::2]
    wav = work / f"{Path(path).stem}.wav"
    make_audio(wav, dur, seg_sets=[a_segs, b_segs], burst_at=None, seed=seed)
    ca, ma = _face_crop(aspect=0.95)
    cb, mb = _face_crop(aspect=0.95, flip=True, tint=(1.1, 0.95, 0.85))
    pw = int(w * 0.40)
    ph = int(pw * ca.shape[0] / ca.shape[1])
    ya = (h - ph) // 2
    xa, xb = int(w * 0.06), int(w * 0.54)
    bg = np.zeros((h, w, 3), np.float32)
    bg[:] = (70, 50, 40)
    bg += (np.linspace(0, 30, w)[None, :, None])
    bg = bg.astype(np.uint8)
    enc = _encoder(path, w, h, fps, wav)
    n = int(dur * fps)
    try:
        for i in range(n):
            t = i / fps
            frame = bg.copy()
            for (crop, mouth, segs, x0, ph0) in ((ca, ma, a_segs, xa, 0.0), (cb, mb, b_segs, xb, 1.0)):
                act = any(a <= t <= b for a, b in segs)
                op = (0.5 + 0.5 * np.sin(2 * np.pi * 4.2 * t + ph0)) if act else 0.0
                face = cv2.resize(_speaking(crop, mouth, op), (pw, ph), interpolation=cv2.INTER_AREA)
                frame[ya:ya + ph, x0:x0 + pw] = face
            enc.stdin.write(frame.tobytes())
    finally:
        enc.stdin.close()
        enc.wait()
    return dict(w=w, h=h, fps=fps, dur=dur, a_segs=a_segs, b_segs=b_segs)
