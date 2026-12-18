"""Virtual camera operator (pure numpy, no I/O).

The path is planned OFFLINE, so it can be non-causal like a human operator who knows what is coming:
  1. targets (faces / action centroid) are interpolated to the frame rate and median-filtered,
  2. a dead-zone with hysteresis makes the camera hold still while the subject wiggles inside the frame,
  3. a big sustained jump becomes a hard CUT (podcast-style speaker switch) instead of a nauseating whip-pan,
  4. each shot between cuts is smoothed with a zero-phase Gaussian, so moves ease in AND out and start slightly
     BEFORE the subject leaves the dead-zone.
"""
from __future__ import annotations

import numpy as np


def gaussian_kernel(sigma):
    sigma = max(1e-3, float(sigma))
    r = max(1, int(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _smooth_segment(v, sigma):
    if len(v) < 2 or sigma < 0.3:
        return v.copy()
    k = gaussian_kernel(sigma)
    r = len(k) // 2
    mode = "reflect" if len(v) > r else "edge"
    return np.convolve(np.pad(v, (r, r), mode=mode), k, mode="valid")


def smooth_shots(v, cuts, sigma):
    """Zero-phase Gaussian smoothing of a 1-D series, independently inside each shot (cuts = start indices)."""
    v = np.asarray(v, dtype=np.float64)
    bounds = sorted({0, len(v), *[int(c) for c in cuts if 0 < c < len(v)]})
    out = np.empty_like(v)
    for a, b in zip(bounds[:-1], bounds[1:]):
        out[a:b] = _smooth_segment(v[a:b], sigma)
    return out


def median_filter(v, w):
    v = np.asarray(v, dtype=np.float64)
    w = max(1, int(w) | 1)
    if w == 1 or len(v) < w:
        return v.copy()
    pad = w // 2
    from numpy.lib.stride_tricks import sliding_window_view
    return np.median(sliding_window_view(np.pad(v, pad, mode="edge"), w), axis=1)


def resample(values, src_t, dst_t):
    """Linear resample of (m,) or (m,k) samples at times src_t onto dst_t (edge-held)."""
    values = np.asarray(values, dtype=np.float64)
    src_t = np.asarray(src_t, dtype=np.float64)
    if values.ndim == 1:
        return np.interp(dst_t, src_t, values)
    return np.stack([np.interp(dst_t, src_t, values[:, k]) for k in range(values.shape[1])], 1)


def hold_with_hysteresis(tx, ty, win_w, win_h, fps, dead=0.10, hold_s=0.30, jump=0.55, cuts=()):
    """Dead-zone follow. tx, ty: per-frame targets. win_w/win_h: crop window size (px) used to scale thresholds.
    -> (held_x, held_y, all_cuts)  where all_cuts includes jump-induced cuts."""
    n = len(tx)
    hx, hy = np.empty(n), np.empty(n)
    cutset = {int(c) for c in cuts if 0 < c < n}
    cur_x, cur_y = float(tx[0]), float(ty[0])
    pend, need = 0, max(1, int(hold_s * fps))
    ww = np.broadcast_to(np.asarray(win_w, dtype=np.float64), (n,))
    wh = np.broadcast_to(np.asarray(win_h, dtype=np.float64), (n,))
    for i in range(n):
        if i in cutset:
            cur_x, cur_y, pend = float(tx[i]), float(ty[i]), 0
        else:
            dx, dy = abs(tx[i] - cur_x) / ww[i], abs(ty[i] - cur_y) / wh[i]
            if max(dx, dy) > dead:
                pend += 1
                if max(dx, dy) > jump and pend >= need:           # sustained big move -> cut
                    cutset.add(i)
                    cur_x, cur_y, pend = float(tx[i]), float(ty[i]), 0
                elif pend >= need:
                    cur_x, cur_y, pend = float(tx[i]), float(ty[i]), 0
            else:
                pend = 0
        hx[i], hy[i] = cur_x, cur_y
    return hx, hy, sorted(cutset)


def plan_camera(ts, targets, n_frames, fps, win_w, win_h, cuts_t=(), dead=0.10, sigma_s=0.45, hold_s=0.30,
                jump=0.55, median_s=0.25):
    """Targets (m,2) at sample times ts (s) -> per-frame camera centre (cx, cy) and the cut frame indices."""
    ft = np.arange(n_frames) / fps
    tg = resample(np.asarray(targets, dtype=np.float64), ts, ft)
    m = max(1, int(median_s * fps))
    tx, ty = median_filter(tg[:, 0], m), median_filter(tg[:, 1], m)
    cut_f = sorted({int(round(t * fps)) for t in cuts_t if 0 < t * fps < n_frames})
    hx, hy, all_cuts = hold_with_hysteresis(tx, ty, win_w, win_h, fps, dead, hold_s, jump, cut_f)
    sg = sigma_s * fps
    return smooth_shots(hx, all_cuts, sg), smooth_shots(hy, all_cuts, sg), all_cuts


def smooth_scalar(ts, values, n_frames, fps, sigma_s=1.0, cuts=()):
    """Per-frame smooth series from sparse samples (zoom / crop width)."""
    v = resample(np.asarray(values, dtype=np.float64), ts, np.arange(n_frames) / fps)
    return smooth_shots(v, cuts, sigma_s * fps)


def clamp_window(cx, cy, cw, ch, rect):
    """Keep a (cw x ch) window centred at (cx, cy) inside rect=(x0, y0, x1, y1). Arrays or scalars."""
    x0, y0, x1, y1 = rect
    cx = np.clip(cx, x0 + cw / 2, x1 - cw / 2)
    cy = np.clip(cy, y0 + ch / 2, y1 - ch / 2)
    return cx, cy


def jitter(path):
    """Mean absolute second difference (px/frame^2) - lower is smoother."""
    p = np.asarray(path, dtype=np.float64)
    return float(np.abs(np.diff(p, 2)).mean()) if len(p) > 2 else 0.0
