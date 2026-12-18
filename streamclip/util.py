"""Small shared helpers: logging, subprocess, time formatting, math, disk cache."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

SR = 16000                      # analysis sample rate (Hz) for all audio feature extraction
ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
FONTS_DIR = ASSETS / "fonts"

_log_lock = threading.Lock()


def log(*a):
    with _log_lock:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def warn(*a):
    log("WARN:", *a)


def sh(cmd, check=True, timeout=None, input=None):
    """Run a command, capture text output; raise RuntimeError with the stderr tail on failure."""
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, input=input)
    if check and r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({r.returncode}): {(r.stderr or '')[-1200:]}")
    return r


def have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


# --------------------------------------------------------------------------- time helpers
def hms_to_sec(s):
    """'1:02:03', '02:03', '95', 95 -> seconds (float). Empty / None -> None."""
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).strip()
    if not s:
        return None
    sec = 0.0
    for p in s.split(":"):
        sec = sec * 60 + float(p)
    return sec


def sec_to_hms(t, ms=False):
    t = max(0.0, float(t))
    h, m, s = int(t // 3600), int(t % 3600 // 60), t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}" if ms else f"{h:02d}:{m:02d}:{int(s):02d}"


def truthy(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on", "y")


# --------------------------------------------------------------------------- math helpers
def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def ease_out_back(x, s=1.70158):
    x = np.clip(x, 0.0, 1.0) - 1.0
    return x * x * ((s + 1) * x + s) + 1.0


def robust_z(v, eps=1e-6):
    """Median/MAD z-score. Safe for spiky data (loudness, chat rate)."""
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return v
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    if mad < eps:                                   # nearly constant -> fall back to std
        mad = max(v.std(), eps)
    return (v - med) / mad


def rank_norm(v):
    """Percentile-rank normalisation to 0..1 (robust to outliers, keeps ordering)."""
    v = np.asarray(v, dtype=np.float64)
    if v.size < 2:
        return np.zeros_like(v)
    order = v.argsort().argsort().astype(np.float64)
    return order / (v.size - 1)


def squash(x, k=1.0):
    """Smooth map of [0, inf) -> [0, 1)."""
    return 1.0 - np.exp(-np.maximum(np.asarray(x, dtype=np.float64), 0) * k)


def smooth(v, w):
    """Centered moving average with edge padding (same length as input)."""
    v = np.asarray(v, dtype=np.float64)
    w = max(1, int(w))
    if w == 1 or v.size == 0:
        return v.copy()
    k = np.ones(w) / w
    pad = w // 2
    vp = np.pad(v, (pad, w - 1 - pad), mode="edge")
    return np.convolve(vp, k, mode="valid")


def ema(v, alpha):
    v = np.asarray(v, dtype=np.float64)
    out = np.empty_like(v)
    if v.size == 0:
        return out
    acc = v[0]
    for i, x in enumerate(v):
        acc = alpha * x + (1 - alpha) * acc
        out[i] = acc
    return out


def noisy_or(parts, weights=None):
    """Combine signals so that agreement raises confidence: 1 - prod(1 - w*p)."""
    parts = [np.clip(np.asarray(p, dtype=np.float64), 0, 1) for p in parts]
    if not parts:
        return 0.0
    weights = weights or [1.0] * len(parts)
    out = np.ones_like(parts[0])
    for p, w in zip(parts, weights):
        out *= 1.0 - np.clip(w, 0, 1) * p
    return 1.0 - out


def interval_overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def iou(a, b):
    """IoU for (x, y, w, h) boxes."""
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def even(v) -> int:
    """Round down to an even integer (video encoders like even sizes)."""
    return int(v) // 2 * 2


# --------------------------------------------------------------------------- caching
def stable_hash(*parts, n=12) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(repr(p).encode("utf-8", "ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:n]


class DiskCache:
    """Tiny JSON cache so a re-run (or a re-render with another style) skips expensive analysis."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key):
        return self.root / f"{key}.json"

    def get(self, key):
        p = self.path(key)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def put(self, key, value):
        try:
            self.path(key).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        except Exception as e:                       # cache must never break a run
            warn("cache write failed:", str(e)[:100])


class Timer:
    def __init__(self, label=""):
        self.label, self.t0 = label, time.time()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        log(f"  [{self.label}] {time.time() - self.t0:.1f}s")

    @property
    def elapsed(self):
        return time.time() - self.t0


def cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count() or 2


def json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not serialisable: {type(o)}")


def dumps(o, **kw):
    return json.dumps(o, default=json_default, ensure_ascii=False, **kw)
