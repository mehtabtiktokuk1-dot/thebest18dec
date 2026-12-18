"""Per-frame motion effects as plain numpy curves (zoom punch-ins, impact shake, jump-cut zoom, slow push).

All curves are deterministic for a given seed so re-renders are reproducible.
"""
from __future__ import annotations

import numpy as np

from .util import clamp, ease_out_back, smoothstep

PUNCH_AMP = {"off": 0.0, "subtle": 0.035, "medium": 0.07, "strong": 0.11}


def punch_curve(n, fps, events, amp=0.07, attack=0.12, hold=0.22, decay=0.55):
    """Zoom factor (>=1) per frame.  events: [(t_seconds, strength 0..1)].  Fast overshoot attack, short hold,
    slow ease-out decay - the classic 'punch-in' used on highlights."""
    z = np.ones(n)
    if amp <= 0 or not events:
        return z
    t = np.arange(n) / fps
    for (t0, s) in events:
        a = amp * (0.55 + 0.45 * clamp(s, 0, 1))
        dt = t - t0
        up = np.clip(dt / attack, 0, 1)
        rise = np.where(dt >= 0, np.minimum(1.12, ease_out_back(up)) , 0.0)
        fall = np.where(dt > attack + hold, 1.0 - smoothstep(np.clip((dt - attack - hold) / decay, 0, 1)), 1.0)
        z = np.maximum(z, 1.0 + a * rise * np.where(dt >= 0, fall, 0.0))
    return z


def push_curve(n, fps, amount=0.04):
    """Slow cinematic push-in across the whole clip (ease in/out)."""
    if amount <= 0 or n < 2:
        return np.ones(n)
    x = np.linspace(0, 1, n)
    return 1.0 + amount * smoothstep(x)


def shake_curve(n, fps, events, amp_px=10.0, seed=7, dur=0.35):
    """Camera shake offsets (dx, dy) in OUTPUT pixels, decaying exponentially after each event."""
    dx, dy = np.zeros(n), np.zeros(n)
    if amp_px <= 0 or not events:
        return dx, dy
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fps
    nx, ny = rng.standard_normal(n), rng.standard_normal(n)
    k = max(1, int(fps / 18))                                   # low-pass the noise -> ~18 Hz wobble, not static
    ker = np.ones(k) / k
    nx, ny = np.convolve(nx, ker, "same"), np.convolve(ny, ker, "same")
    env = np.zeros(n)
    for (t0, s) in events:
        d = t - t0
        e = np.where(d >= 0, np.exp(-d / (dur / 3.0)), 0.0) * (0.5 + 0.5 * clamp(s, 0, 1))
        env = np.maximum(env, e)
    return nx * env * amp_px * 1.6, ny * env * amp_px * 1.6


def jumpcut_zoom(n, fps, cut_times, base=1.0, alt=1.09):
    """Alternate between two framings after every cut (hides jump cuts, keeps talking heads lively)."""
    z = np.full(n, base)
    if not cut_times:
        return z
    idx = sorted({int(round(t * fps)) for t in cut_times if 0 < t * fps < n})
    state = False
    last = 0
    for i in idx + [n]:
        if state:
            z[last:i] = alt
        state = not state
        last = i
    return z


def choose_events(excite, words, dur, hook_secs=0.0, max_events=6, min_gap=2.6, edge=0.8, emph_bonus=0.25):
    """Pick moments for punches/shake/SFX.

    excite  per-second 0..1 excitement of the clip (len ~ dur) or None
    words   [{'w','s','e','emph'}] clip-relative
    -> [(t, strength)] sorted by time (min_gap apart, away from the very start/end)
    """
    cand = []
    if excite is not None and len(excite) > 2:
        ex = np.asarray(excite, dtype=np.float64)
        for i in range(1, len(ex) - 1):
            if ex[i] >= ex[i - 1] and ex[i] >= ex[i + 1] and ex[i] > 0.45:
                cand.append((i + 0.5, float(ex[i])))
    for w in words or []:
        if w.get("emph"):
            cand.append((float(w["s"]), 0.55 + emph_bonus))
    cand = [(t, s) for t, s in cand if edge <= t <= dur - edge and t >= hook_secs * 0.0]
    cand.sort(key=lambda x: -x[1])
    out = []
    for t, s in cand:
        if all(abs(t - u) >= min_gap for u, _ in out):
            out.append((t, min(1.0, s)))
        if len(out) >= max_events:
            break
    return sorted(out)
