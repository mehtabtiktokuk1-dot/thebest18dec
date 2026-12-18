"""Layout planning (what goes where, per-frame virtual-camera paths) and the frame compositor.

A layout is a list of `Panel`s.  Every panel shows a moving window of the SOURCE frame (centre + width per frame,
height follows from the panel's aspect ratio) in a rectangle of the 9:16 canvas.  That one primitive covers all
styles: fill / talk (one full-canvas panel), split (cam panel + game panel), pip (full panel + round bubble),
blur / letterbox (a panel whose window is the whole frame, over a blurred copy of itself), duo (two stacked
face panels).  Windows are sampled with sub-pixel affine warps so slow pans/zooms are perfectly smooth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import clamp_window, plan_camera, resample, smooth_scalar
from .faces import build_tracks, mouth_activity, pick_speaker, track_series
from .util import clamp, even, log, smooth, warn
from .visual import VisualAnalysis, attention_points

TOP_SAFE, BOT_SAFE = 0.15, 0.74          # fractions of canvas height free of platform UI (rough, shared by TikTok/Reels/Shorts)


def canvas_size(cfg):
    w = int(cfg.resolution or 1080)
    return w, even(w * 16 / 9)


# --------------------------------------------------------------------------- data
@dataclass
class Panel:
    name: str
    dst: tuple                                   # x, y, w, h on the canvas
    cx: np.ndarray                               # per source frame: window centre / width in SOURCE px
    cy: np.ndarray
    cw: np.ndarray
    zoomable: float = 1.0                        # share of zoom punch / shake applied to this panel
    radius: int = 0                              # rounded corners (px); >= min(w,h)/2 gives a circle
    border: int = 0
    border_color: tuple = (255, 255, 255)        # BGR
    shadow: bool = False
    hide: tuple = None                           # source-px rect to paint over (the facecam) before cropping
    bounds: tuple = None                         # source-px rect the window must stay inside
    glow: np.ndarray = None                      # per source frame 0..1 (active speaker ring)
    glow_color: tuple = (60, 220, 255)


@dataclass
class Plan:
    layout: str
    W: int
    H: int
    fps: float
    n: int                                       # source frames
    panels: list
    bg: str = "blur"                             # blur | dark
    decor: list = field(default_factory=list)    # (x, y, w, h, BGR, alpha)
    caption_y: float = 0.0                       # canvas px (0 = style default)
    hook_y: float = 0.0
    zoom: np.ndarray = None                      # per OUTPUT frame
    shake: tuple = None                          # (dx, dy) per OUTPUT frame, canvas px
    notes: list = field(default_factory=list)
    cam: dict = None
    info: dict = field(default_factory=dict)
    adaptive: dict = None                         # optional per-source-frame solo / duo / wide layout plan

    def layout_info(self):
        """Hints for the caption renderer, expressed in its 1080x1920 coordinate system."""
        k = 1080.0 / self.W
        d = {"layout": self.layout}
        if self.caption_y:
            d["caption_y"] = self.caption_y * k
        if self.hook_y:
            d["hook_y"] = self.hook_y * k
        return d


@dataclass
class Ctx:
    cfg: object
    sw: int
    sh: int
    fps: float
    n: int
    va: VisualAnalysis
    cam: dict = None                             # {"rect": normalised (x0,y0,x1,y1), "face": (cx,cy)|None, "auto": bool}
    speech: np.ndarray = None                    # per va sample 0..1
    W: int = 1080
    H: int = 1920


# --------------------------------------------------------------------------- small helpers
def _fill_nan(a, default):
    a = np.asarray(a, dtype=np.float64).copy()
    ok = ~np.isnan(a)
    if not ok.any():
        return np.full_like(a, default)
    idx = np.arange(len(a))
    return np.interp(idx, idx[ok], a[ok])


def _inside(face, rect_px, margin=0.15):
    x0, y0, x1, y1 = rect_px
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    return x0 - mx <= face.cx <= x1 + mx and y0 - my <= face.cy <= y1 + my


def _rect_px(rect, sw, sh):
    return (rect[0] * sw, rect[1] * sh, rect[2] * sw, rect[3] * sh)


def _const(v, n):
    return np.full(n, float(v))


def _window_path(ctx, tx_px, ty_px, cw, ch, bounds, dead=0.08, sigma=0.5, hold=0.3, jump=0.55, track=True):
    """Camera path from per-sample targets (px) for a window of (cw, ch) px (scalars or per-frame arrays)."""
    n, va = ctx.n, ctx.va
    if not track:
        cx = np.full(n, float(np.median(tx_px)))
        cy = np.full(n, float(np.median(ty_px)))
    else:
        cx, cy, _ = plan_camera(va.times, np.stack([tx_px, ty_px], 1), n, ctx.fps, cw, ch, cuts_t=va.cuts_t,
                                dead=dead, sigma_s=sigma, hold_s=hold, jump=jump)
    cwa = np.broadcast_to(np.asarray(cw, dtype=np.float64), (n,))
    cha = np.broadcast_to(np.asarray(ch, dtype=np.float64), (n,))
    x0, y0, x1, y1 = bounds
    cx = np.clip(cx, x0 + cwa / 2, np.maximum(x0 + cwa / 2, x1 - cwa / 2))
    cy = np.clip(cy, y0 + cha / 2, np.maximum(y0 + cha / 2, y1 - cha / 2))
    return cx, cy


def concentration(va, exclude=()):
    """0..1: how concentrated the on-screen action is in a few cells (1 = a single hot spot)."""
    g = va.motion_grid.astype(np.float64).copy()
    GH, GW = g.shape[1:]
    xs, ys = (np.arange(GW) + 0.5) / GW, (np.arange(GH) + 0.5) / GH
    for (x0, y0, x1, y1) in exclude:
        m = ((ys >= y0) & (ys <= y1))[:, None] & ((xs >= x0) & (xs <= x1))[None, :]
        g[:, m] = 0
    flat = g.reshape(len(g), -1)
    tot = flat.sum(1) + 1e-9
    top = np.sort(flat, 1)[:, -8:].sum(1)
    w = tot / tot.sum()
    return float((top / tot * w).sum())


# --------------------------------------------------------------------------- faces / cam analysis
def cam_visibility(ctx: Ctx):
    """Fraction of samples in which a face is inside the facecam rectangle."""
    if not ctx.cam:
        return 0.0
    r = _rect_px(ctx.cam["rect"], ctx.sw, ctx.sh)
    hit = sum(1 for fs in ctx.va.faces if any(_inside(f, r) for f in fs))
    return hit / max(1, ctx.va.n)


def split_faces(ctx: Ctx):
    """-> (cam_dets, other_dets): per-sample face lists inside / outside the facecam rectangle."""
    if not ctx.cam:
        return [[] for _ in ctx.va.faces], ctx.va.faces
    r = _rect_px(ctx.cam["rect"], ctx.sw, ctx.sh)
    cam, other = [], []
    for fs in ctx.va.faces:
        cam.append([f for f in fs if _inside(f, r)])
        other.append([f for f in fs if not _inside(f, r)])
    return cam, other


def main_tracks(tracks, n, sw, min_presence=0.30, min_w=0.05):
    out = []
    for t in tracks:
        ws = [f.w for _, f in t.obs]
        if t.n / max(1, n) >= min_presence and float(np.median(ws)) >= min_w * sw:
            out.append(t)
    return sorted(out, key=lambda t: -(t.n * float(np.median([f.w for _, f in t.obs]))))


# --------------------------------------------------------------------------- layout decision
def decide_layout(ctx: Ctx, cam_vis, other_tracks):
    """-> (layout, reason).  Honours cfg.layout, falls back when the requested one is impossible."""
    want = ctx.cfg.layout
    if want == "crop":
        want = "letterbox"
    has_cam = bool(ctx.cam) and cam_vis >= (0.12 if not ctx.cam.get("auto", True) else 0.2)
    if ctx.cam and not ctx.cam.get("auto", True):
        has_cam = True                                           # manual rectangle: always trust the user
    tracks = main_tracks(other_tracks, ctx.va.n, ctx.sw)
    # In gameplay, a face inside the game world is not a talking-head subject. Only
    # a separately detected webcam should trigger the facecam/gameplay split.
    if want == "auto" and ctx.cfg.niche == "gaming":
        return ("split", "facecam found") if has_cam else ("fill", "gaming: keep gameplay as the main subject")
    overlap2 = False
    if len(tracks) >= 2:
        a, b = tracks[0], tracks[1]
        ia = {i for i, _ in a.obs}
        ib = {i for i, _ in b.obs}
        overlap2 = len(ia & ib) >= 0.35 * min(len(ia), len(ib))

    if want == "auto":
        if has_cam:
            return "split", "facecam found"
        if overlap2:
            return "duo", "two people on screen"
        if tracks:
            return "talk", "one dominant face"
        return "fill", "gameplay / scene without face"
    if want in ("split", "pip") and not has_cam:
        warn(f"layout={want} needs a facecam but none is visible in this clip - falling back")
        if tracks:
            return "talk", "no facecam; face found"
        return "fill", "no facecam"
    if want == "duo" and not overlap2:
        return ("talk", "only one face") if tracks else ("fill", "no faces")
    if want == "talk" and not tracks:
        return "fill", "no face to follow"
    return want, "as requested"


# --------------------------------------------------------------------------- panel builders
def _cam_window(ctx: Ctx, cam_dets, rect_px_, pa, face_frac=None, follow=True, inset=0.015):
    """Window path (cx, cy, cw) inside the facecam rect for a panel with aspect pa = w/h, centred on the face."""
    n, va = ctx.n, ctx.va
    x0, y0, x1, y1 = rect_px_
    iw, ih = (x1 - x0), (y1 - y0)
    bx0, by0, bx1, by1 = x0 + inset * iw, y0 + inset * ih, x1 - inset * iw, y1 - inset * ih
    cw0 = min(bx1 - bx0, (by1 - by0) * pa)
    if face_frac is None:                                        # head (incl. hair) ~ 55 % of the panel height
        face_frac = clamp(0.55 / (1.26 * pa), 0.2, 0.5)
    tracks = build_tracks(cam_dets, min_obs=2)
    if not tracks or not follow:
        cx = _const((bx0 + bx1) / 2, n)
        cy = _const((by0 + by1) / 2, n)
        return cx, cy, _const(cw0, n), (bx0, by0, bx1, by1)
    tr = tracks[0]
    ser = track_series(tr, va.n)
    fx = _fill_nan(ser[:, 0], (x0 + x1) / 2)
    fy = _fill_nan(ser[:, 1], (y0 + y1) / 2)
    fw = _fill_nan(ser[:, 2], 0.3 * iw)
    fh = _fill_nan(ser[:, 3], 0.38 * ih)
    cw_t = np.clip(fw / face_frac, 0.62 * cw0, cw0)
    cw = smooth_scalar(va.times, cw_t, n, ctx.fps, sigma_s=1.5)
    ty = fy - 0.10 * fh                                         # centre on head + hair, not just the face box
    cx, cy, _ = plan_camera(va.times, np.stack([fx, ty], 1), n, ctx.fps, cw, cw / pa, cuts_t=(), dead=0.12,
                            sigma_s=0.9, hold_s=0.4, jump=2.0)
    cx = np.clip(cx, bx0 + cw / 2, np.maximum(bx0 + cw / 2, bx1 - cw / 2))
    cy = np.clip(cy, by0 + cw / pa / 2, np.maximum(by0 + cw / pa / 2, by1 - cw / pa / 2))
    return cx, cy, cw, (bx0, by0, bx1, by1)


def _game_window(ctx: Ctx, dw, dh, fit, exclude, bounds=None):
    """Window path (cx, cy, cw) for the gameplay / scene panel of size dw x dh."""
    cfg, n, sw, sh = ctx.cfg, ctx.n, ctx.sw, ctx.sh
    bounds = bounds or (0, 0, sw, sh)
    pa = dw / dh
    gz = max(1.0, float(cfg.game_zoom or 1.0))
    if fit == "wide":
        return _const(sw / 2, n), _const(sh / 2, n), _const(sw / gz, n), bounds
    ch = sh / gz
    cw = ch * pa
    if cw > sw:
        cw, ch = float(sw), sw / pa
    focus = cfg.game_focus
    bias = {"left": 0.30, "center": 0.5, "right": 0.70}.get(focus, 0.5)
    if fit == "fill" or not cfg.track:
        return _const(bias * sw if focus != "auto" else sw / 2, n), _const(sh / 2, n), _const(cw, n), bounds
    att = attention_points(ctx.va, exclude=exclude, center=(bias if focus != "auto" else 0.5, 0.5))
    cx, cy = _window_path(ctx, att[:, 0] * sw, att[:, 1] * sh, cw, ch, bounds, dead=0.07, sigma=0.55, jump=0.6)
    return cx, cy, _const(cw, n), bounds


def _face_target_window(ctx: Ctx, tr, dw, dh, face_frac=0.36, eye_y=0.38, min_zoom=0.55, bounds=None, fw_fixed=None):
    """Window around one face track for a panel of dw x dh (talking-head framing)."""
    n, va, sw, sh = ctx.n, ctx.va, ctx.sw, ctx.sh
    pa = dw / dh
    cw_max = min(sw, sh * pa)
    ser = track_series(tr, va.n, max_hold=int(2 * va.fps))
    fx, fy = _fill_nan(ser[:, 0], sw / 2), _fill_nan(ser[:, 1], sh / 2)
    fw = _fill_nan(ser[:, 2], 0.12 * sw) if fw_fixed is None else np.full(len(ser), float(fw_fixed))
    cw_t = np.clip(fw / face_frac, min_zoom * cw_max, cw_max)
    cw = smooth_scalar(va.times, cw_t, n, ctx.fps, sigma_s=1.4)
    ty = fy + (0.5 - eye_y) * cw_t / pa
    bounds = bounds or (0, 0, sw, sh)
    cx, cy = _window_path(ctx, fx, ty, cw, cw / pa, bounds, dead=0.10, sigma=0.5, hold=0.35, jump=0.6,
                          track=ctx.cfg.track)
    return cx, cy, cw, bounds


def _speaker_series(ctx: Ctx, tracks):
    n = ctx.va.n
    acts = {t.id: mouth_activity(t, n) for t in tracks}
    speech = ctx.speech if ctx.speech is not None and len(ctx.speech) == n else np.ones(n)
    return pick_speaker(tracks, acts, speech, ctx.va.fps)


# --------------------------------------------------------------------------- layout planners
def plan_layout(ctx: Ctx) -> Plan:
    cfg, W, H, n = ctx.cfg, ctx.W, ctx.H, ctx.n
    k = W / 1080.0
    cam_dets, other_dets = split_faces(ctx)
    cam_vis = cam_visibility(ctx)
    other_tracks = build_tracks(other_dets, min_obs=3)

    # Podcast and IRL footage is commonly edited from a changing set of camera shots.
    # Select a layout per frame instead of locking the whole clip to its opening shot.
    if cfg.niche in ("podcast", "irl") and cfg.layout in ("auto", "talk", "duo") and not ctx.cam:
        plan = _plan_adaptive_talk(ctx, other_tracks)
        plan.notes = list(plan.notes)
        plan.info = {"layout": plan.layout, "reason": "per-frame speaker-aware framing",
                     "cam_visible": round(cam_vis, 2), "faces_tracked": len(other_tracks),
                     "panels": [p.name for p in plan.panels],
                     "adaptive_modes": {"wide": int(np.sum(plan.adaptive["mode"] == 0)),
                                        "solo": int(np.sum(plan.adaptive["mode"] == 1)),
                                        "duo": int(np.sum(plan.adaptive["mode"] == 2))}}
        return plan

    layout, why = decide_layout(ctx, cam_vis, other_tracks)
    notes = [f"layout={layout} ({why})"]
    cam_px = _rect_px(ctx.cam["rect"], ctx.sw, ctx.sh) if ctx.cam else None
    excl = [tuple(ctx.cam["rect"])] if ctx.cam else []
    plan = Plan(layout, W, H, ctx.fps, n, [], cam=ctx.cam)

    if layout == "split":
        plan = _plan_split(ctx, plan, cam_dets, cam_px, excl, notes)
    elif layout == "pip":
        plan = _plan_pip(ctx, plan, cam_dets, cam_px, excl, notes)
    elif layout == "duo":
        plan = _plan_duo(ctx, plan, other_tracks, notes)
    elif layout == "talk":
        plan = _plan_talk(ctx, plan, other_tracks, notes)
    elif layout in ("blur", "letterbox"):
        plan = _plan_wide(ctx, plan, other_tracks, layout, notes)
    else:
        plan = _plan_fill(ctx, plan, other_tracks, excl if ctx.cam and cam_vis > 0.2 else [], notes)
    plan.notes = notes
    plan.info = {"layout": plan.layout, "reason": why, "cam_visible": round(cam_vis, 2),
                 "faces_tracked": len(other_tracks), "panels": [p.name for p in plan.panels]}
    return plan


def _stable_face_modes(raw, min_run=2):
    """Suppress one-sample face-count flicker without delaying sustained layout changes."""
    a = np.asarray(raw, dtype=np.int8).copy()
    if len(a) < 2:
        return a
    i = 0
    while i < len(a):
        j = i + 1
        while j < len(a) and a[j] == a[i]:
            j += 1
        if j - i < min_run:
            left = a[i - 1] if i else None
            right = a[j] if j < len(a) else None
            replacement = left if left is not None and (right is None or left == right) else right
            if replacement is not None:
                a[i:j] = replacement
        i = j
    return a


def _adaptive_ids(ctx, tracks):
    """Build stable per-analysis-sample face presence and a solo-speaker identity series."""
    va = ctx.va
    # Keep shorter camera appearances: a guest may be visible for only a small part of a clip.
    tracks = [t for t in tracks if t.n >= 2 and float(np.median([f.w for _, f in t.obs])) >= 0.025 * ctx.sw]
    tracks.sort(key=lambda t: -(t.n * float(np.median([f.w * f.h for _, f in t.obs]))))
    tracks = tracks[:8]                         # bound planning cost on busy multi-person scenes
    if not tracks:
        return [], np.zeros(va.n, np.int8), np.full(va.n, -1, np.int32), [[] for _ in range(va.n)]

    present = [[] for _ in range(va.n)]
    face_at_sample = [{} for _ in range(va.n)]
    for tr in tracks:
        for i, face in tr.obs:
            if 0 <= i < va.n and tr.id not in face_at_sample[i]:
                present[i].append(tr.id)
                face_at_sample[i][tr.id] = face
    # Order more-than-two detections by their actual size in this sample, then by id.
    for i in range(va.n):
        present[i].sort(key=lambda tid: (-(face_at_sample[i][tid].w * face_at_sample[i][tid].h), tid))

    raw = np.array([2 if len(v) >= 2 else (1 if len(v) == 1 else 0) for v in present], dtype=np.int8)
    modes = _stable_face_modes(raw, min_run=2)

    acts = {t.id: mouth_activity(t, va.n) for t in tracks}
    speech = ctx.speech if ctx.speech is not None and len(ctx.speech) == va.n else np.ones(va.n)
    active = pick_speaker(tracks, acts, speech, va.fps)
    solo = np.full(va.n, -1, dtype=np.int32)
    last_id, last_seen = -1, -10 ** 6
    for i in range(va.n):
        ids = present[i]
        if modes[i] == 1:
            if len(ids) == 1:
                chosen = ids[0]
            elif len(ids) > 1:
                chosen = active[i] if active[i] in ids else ids[0]
            else:
                chosen = last_id if i - last_seen <= max(2, int(0.65 * va.fps)) else -1
            if chosen >= 0:
                last_id, last_seen = int(chosen), i
            solo[i] = chosen
        elif modes[i] == 2 and len(ids) == 1:
            # A short detector dropout may be held during a duo shot, but does not
            # turn the second panel into an empty crop for a prolonged interval.
            solo[i] = ids[0]
    return tracks, modes, solo, present


def _adaptive_duo_pair(ctx, tracks):
    """Choose the pair that is most often genuinely visible together."""
    if len(tracks) < 2:
        return None
    present = [set() for _ in range(ctx.va.n)]
    for tr in tracks:
        for i, _ in tr.obs:
            if 0 <= i < len(present):
                present[i].add(tr.id)
    best, best_score = None, -1.0
    for i, a in enumerate(tracks):
        for b in tracks[i + 1:]:
            together = sum(a.id in row and b.id in row for row in present)
            if together <= 0:
                continue
            pa = a.n / max(1, ctx.va.n)
            pb = b.n / max(1, ctx.va.n)
            score = together + 0.15 * min(a.n, b.n) + 0.05 * (pa + pb) * ctx.va.n
            if score > best_score:
                best, best_score = (a.id, b.id), score
    if best is None:
        return None
    lookup = {t.id: t for t in tracks}
    # Consistent left-to-right order: left person on top, right person below.
    return tuple(sorted(best, key=lambda tid: float(np.median([f.cx for _, f in lookup[tid].obs]))))


def _plan_adaptive_talk(ctx, all_tracks):
    """Per-frame podcast / IRL framing: one face fills the canvas; two faces stack vertically."""
    cfg, W, H, n = ctx.cfg, ctx.W, ctx.H, ctx.n
    tracks, modes_sample, solo_sample, present_sample = _adaptive_ids(ctx, all_tracks)
    lookup = {t.id: t for t in tracks}
    pair = _adaptive_duo_pair(ctx, tracks)

    # Paths are planned at output/source fps, while detection runs at a cheaper 6 fps.
    sample_ix = np.clip(np.rint(np.arange(n) / max(1e-6, ctx.fps) * ctx.va.fps).astype(int),
                         0, max(0, ctx.va.n - 1))
    mode = modes_sample[sample_ix] if ctx.va.n else np.zeros(n, np.int8)
    solo_id = solo_sample[sample_ix] if ctx.va.n else np.full(n, -1, np.int32)

    # Create a safe no-face fallback using motion-aware framing rather than a stale face crop.
    wide_cx, wide_cy, wide_cw, _ = _game_window(ctx, W, H, "smart", [])
    wide = Panel("wide", (0, 0, W, H), wide_cx, wide_cy, wide_cw, 1.0)

    solo_panels = {}
    for tid, tr in lookup.items():
        cx, cy, cw, bounds = _face_target_window(ctx, tr, W, H, face_frac=0.32, eye_y=0.38, min_zoom=0.55)
        solo_panels[tid] = Panel(f"solo_{tid}", (0, 0, W, H), cx, cy, cw, 1.0, bounds=bounds)

    duo_panels = {}
    if pair is not None:
        seam = even(0.07 * H)
        ph = even((H - seam) // 2)
        dst_y = (0, ph + seam)
        for j, tid in enumerate(pair):
            tr = lookup[tid]
            cx, cy, cw, bounds = _face_target_window(ctx, tr, W, ph, face_frac=0.29, eye_y=0.39,
                                                      min_zoom=0.50)
            duo_panels[tid] = Panel(f"duo_{tid}", (0, dst_y[j], W, ph), cx, cy, cw, 0.55, bounds=bounds)

    # A two-person mode is valid only when the selected pair are both actually present.
    if pair is None:
        # There may still be two visible people, but no stable pair can be held
        # across the clip; focus the active speaker instead of dropping to wide.
        mode[mode == 2] = 1
    else:
        pair_ids = set(pair)
        pair_present = np.array([pair_ids.issubset(set(ids)) for ids in present_sample], dtype=bool)
        mode[mode == 2] = np.where(pair_present[sample_ix[mode == 2]], 2, 1)

    # If a duo sample was downgraded to solo (e.g. a third-person cutaway), pick
    # the visible/active face. Brief detector dropouts hold the previous target.
    active_sample = _speaker_series(ctx, tracks) if tracks else [-1] * ctx.va.n
    last_id, last_seen = -1, -10 ** 6
    for i in range(len(solo_id)):
        if mode[i] == 1:
            if solo_id[i] < 0:
                ids = present_sample[int(sample_ix[i])] if ctx.va.n else []
                spk = active_sample[int(sample_ix[i])] if ctx.va.n else -1
                chosen = spk if spk in ids else (ids[0] if ids else -1)
                if chosen >= 0:
                    solo_id[i] = int(chosen)
                elif i - last_seen <= max(2, int(0.65 * ctx.fps)) and last_id in solo_panels:
                    solo_id[i] = last_id
                else:
                    mode[i] = 0
            if mode[i] == 1 and solo_id[i] >= 0:
                last_id, last_seen = int(solo_id[i]), i
        elif mode[i] == 2:
            last_id, last_seen = -1, -10 ** 6

    # Camera-switch cross-dissolves: blend old/new crop windows over ~0.18 s.
    transition_from = np.full(n, -1, dtype=np.int32)
    transition_alpha = np.ones(n, dtype=np.float32)
    fade_frames = max(2, int(round(0.18 * ctx.fps)))
    prev = -1
    for i in range(n):
        cur = int(solo_id[i]) if mode[i] == 1 else -1
        if cur >= 0 and prev >= 0 and cur != prev:
            end = min(n, i + fade_frames)
            for j in range(i, end):
                transition_from[j] = prev
                transition_alpha[j] = min(1.0, (j - i + 1) / max(1, end - i))
        if cur >= 0:
            prev = cur
        elif mode[i] == 2:
            prev = -1

    panels = [wide, *solo_panels.values(), *duo_panels.values()]
    plan = Plan("adaptive", W, H, ctx.fps, n, panels, bg="dark")
    plan.adaptive = {"mode": mode.astype(np.int8), "solo_id": solo_id.astype(np.int32),
                     "solo_panels": solo_panels, "duo_panels": duo_panels, "duo_ids": pair,
                     "wide": wide, "transition_from": transition_from,
                     "transition_alpha": transition_alpha}
    plan.caption_y = 0.50 * H
    plan.hook_y = 0.12 * H
    plan.notes = ["adaptive podcast/IRL camera: solo full-screen, duo stacked, motion-smoothed face follow",
                  f"tracked {len(tracks)} face tracks; duo pair {pair if pair else 'not available'}",
                  f"camera-switch cross-dissolve {fade_frames / max(1.0, ctx.fps):.2f}s"]
    return plan


def _resolve_game_fit(ctx, excl, has_cam=False):
    fit = ctx.cfg.game_fit
    if fit != "auto":
        return {"fill": "fill", "smart": "smart", "wide": "wide"}.get(fit, "smart")
    if has_cam or not ctx.cfg.track:
        return "smart" if ctx.cfg.track else "fill"
    c = concentration(ctx.va, excl)
    return "smart" if c >= 0.40 else "wide"


def _hide_if_needed(panel, cam_px):
    """Mark the panel to paint over the facecam when its window can reach it (so the cam is not shown twice)."""
    if cam_px is None:
        return
    x0, y0, x1, y1 = cam_px
    pa = panel.dst[2] / panel.dst[3]
    ch = panel.cw / pa
    wx0, wx1 = panel.cx - panel.cw / 2, panel.cx + panel.cw / 2
    wy0, wy1 = panel.cy - ch / 2, panel.cy + ch / 2
    overlap = (wx1 > x0) & (wx0 < x1) & (wy1 > y0) & (wy0 < y1)
    if overlap.any():
        m = 0.012                                                # cover the overlay's frame / drop shadow too
        mx, my = m * (cam_px[2] - cam_px[0]) * 2, m * (cam_px[3] - cam_px[1]) * 2
        panel.hide = tuple(int(round(v)) for v in (cam_px[0] - mx, cam_px[1] - my, cam_px[2] + mx, cam_px[3] + my))


def _plan_split(ctx, plan, cam_dets, cam_px, excl, notes):
    cfg, W, H, n = ctx.cfg, ctx.W, ctx.H, ctx.n
    k = W / 1080.0
    cw_px, ch_px = cam_px[2] - cam_px[0], cam_px[3] - cam_px[1]
    asp = cw_px / max(1.0, ch_px)
    sr = str(cfg.split_ratio).strip().lower()
    try:
        ratio = clamp(float(sr), 0.2, 0.55) if sr not in ("auto", "") else None
    except ValueError:
        ratio = None
    if ratio is None:
        ratio = clamp((W / asp) / H, 0.28, 0.40)
        notes.append(f"split ratio auto = {ratio:.2f} (cam aspect {asp:.2f})")
    cam_h = even(H * ratio)
    seam = 0
    cam_panel_dst = (0, 0, W, cam_h)
    ccx, ccy, ccw, cbounds = _cam_window(ctx, cam_dets, cam_px, W / cam_h, follow=cfg.track)
    cam_p = Panel("cam", cam_panel_dst, ccx, ccy, ccw, zoomable=0.35, bounds=cbounds)
    gh = H - cam_h
    fit = _resolve_game_fit(ctx, excl, has_cam=True)
    notes.append(f"game panel fit={fit}")
    if fit == "wide":
        gw_h = even(W * ctx.sh / ctx.sw)
        gy = cam_h + max(0, (gh - gw_h) // 2)
        gcx, gcy, gcw, gb = _game_window(ctx, W, gw_h, "wide", excl)
        game_p = Panel("game", (0, gy, W, gw_h), gcx, gcy, gcw, 1.0)
        plan.bg = "blur"
    else:
        gcx, gcy, gcw, gb = _game_window(ctx, W, gh, fit, excl)
        game_p = Panel("game", (0, cam_h, W, gh), gcx, gcy, gcw, 1.0)
        plan.bg = "dark"
    _hide_if_needed(game_p, cam_px)
    plan.panels = [game_p, cam_p]
    line = max(3, int(round(6 * k)))
    plan.decor = [(0, cam_h - line // 2, W, line, (255, 255, 255), 0.9)]
    plan.hook_y = cam_h + 0.075 * H
    return plan


def _plan_pip(ctx, plan, cam_dets, cam_px, excl, notes):
    cfg, W, H, n = ctx.cfg, ctx.W, ctx.H, ctx.n
    k = W / 1080.0
    bs = even(clamp(cfg.pip_size, 0.2, 0.55) * W)
    margin = int(0.045 * W)
    pos = cfg.pip_pos
    x = margin if "left" in pos else (W - margin - bs if "right" in pos else (W - bs) // 2)
    y = int(TOP_SAFE * H) + int(0.01 * H) if pos.startswith("top") else int(BOT_SAFE * H) - bs
    fit = _resolve_game_fit(ctx, excl, has_cam=False)
    if fit == "fill" and cfg.game_fit == "auto":
        fit = "smart"
    if fit == "wide":
        gw_h = even(W * ctx.sh / ctx.sw)
        gy = int(0.50 * H - gw_h / 2)
        gcx, gcy, gcw, _ = _game_window(ctx, W, gw_h, "wide", excl)
        main = Panel("game", (0, gy, W, gw_h), gcx, gcy, gcw, 1.0)
        plan.bg = "blur"
    else:
        gcx, gcy, gcw, _ = _game_window(ctx, W, H, fit, excl)
        main = Panel("game", (0, 0, W, H), gcx, gcy, gcw, 1.0)
        plan.bg = "dark"
    _hide_if_needed(main, cam_px)
    ccx, ccy, ccw, cb = _cam_window(ctx, cam_dets, cam_px, 1.0, follow=cfg.track)
    bub = Panel("cam", (x, y, bs, bs), ccx, ccy, ccw, zoomable=0.0, radius=bs // 2, border=max(3, int(5 * k)),
                shadow=True, bounds=cb)
    plan.panels = [main, bub]
    notes.append(f"pip bubble {cfg.pip_pos}, main fit={fit}")
    return plan


def _plan_fill(ctx, plan, tracks, excl, notes):
    cfg, W, H = ctx.cfg, ctx.W, ctx.H
    fit = _resolve_game_fit(ctx, excl, has_cam=False)
    if fit == "wide" and cfg.layout == "fill":                   # explicitly asked for a full-screen crop
        fit = "smart"
    if fit == "wide":
        plan.layout = "blur"
        return _plan_wide(ctx, plan, tracks, "blur", notes)
    cx, cy, cw, _ = _game_window(ctx, W, H, fit, excl)
    plan.panels = [Panel("main", (0, 0, W, H), cx, cy, cw, 1.0)]
    plan.bg = "dark"
    notes.append(f"fit={fit}")
    return plan


def _plan_wide(ctx, plan, tracks, layout, notes):
    cfg, W, H = ctx.cfg, ctx.W, ctx.H
    plan.bg = "dark" if cfg.bg == "black" else "blur"
    if layout == "letterbox":
        ph = even(W * 5 / 4)                                      # classic 4:5 band
        dst = (0, even(0.5 * (H - ph)), W, ph)
        pa = W / ph
        gz = max(1.0, cfg.game_zoom)
        ch = ctx.sh / gz
        cw = min(ctx.sw, ch * pa)
        if tracks and cfg.focus == "auto" and cfg.track:
            cx, cy, cwa, _ = _face_target_window(ctx, main_tracks(tracks, ctx.va.n, ctx.sw)[0] if main_tracks(
                tracks, ctx.va.n, ctx.sw) else tracks[0], W, ph, face_frac=0.30, eye_y=0.40, min_zoom=0.8)
        else:
            bias = {"left": 0.30, "right": 0.70}.get(cfg.focus, 0.5)
            att = attention_points(ctx.va, center=(bias, 0.5), strength=0.5 if cfg.focus == "auto" else 0.0)
            cx, cy = _window_path(ctx, att[:, 0] * ctx.sw, att[:, 1] * ctx.sh, cw, cw / pa, (0, 0, ctx.sw, ctx.sh))
            cwa = _const(cw, ctx.n)
        plan.panels = [Panel("main", dst, cx, cy, cwa, 1.0)]
        plan.caption_y = 0.63 * H
        return plan
    gh = even(W * ctx.sh / ctx.sw)
    gy = int(0.40 * H - gh / 2)
    gcx, gcy, gcw, _ = _game_window(ctx, W, gh, "wide", [])
    plan.panels = [Panel("main", (0, gy, W, gh), gcx, gcy, gcw, 1.0)]
    plan.hook_y = max(0.10 * H, gy - 0.07 * H)
    return plan


def _plan_talk(ctx, plan, tracks, notes):
    cfg, W, H, n = ctx.cfg, ctx.W, ctx.H, ctx.n
    mt = main_tracks(tracks, ctx.va.n, ctx.sw) or tracks
    if len(mt) >= 2 and ctx.va.n > 1:
        spk = _speaker_series(ctx, mt)
        by_id = {t.id: t for t in mt}
        tx = np.full(ctx.va.n, ctx.sw / 2.0)
        ty = np.full(ctx.va.n, ctx.sh / 2.0)
        fw = np.full(ctx.va.n, 0.15 * ctx.sw)
        series = {t.id: track_series(t, ctx.va.n, max_hold=int(2 * ctx.va.fps)) for t in mt}
        for i, sid in enumerate(spk):
            s = series.get(sid)
            if s is not None and not np.isnan(s[i]).any():
                tx[i], ty[i], fw[i] = s[i, 0], s[i, 1], s[i, 2]
            else:
                best = max(series.values(), key=lambda a: 0 if np.isnan(a[i]).any() else a[i, 2])
                if not np.isnan(best[i]).any():
                    tx[i], ty[i], fw[i] = best[i, 0], best[i, 1], best[i, 2]
        pa = W / H
        cw_max = min(ctx.sw, ctx.sh * pa)
        cw_t = np.clip(fw / 0.36, 0.55 * cw_max, cw_max)
        cw = smooth_scalar(ctx.va.times, cw_t, n, ctx.fps, sigma_s=1.4)
        cx, cy = _window_path(ctx, tx, ty + 0.12 * cw_t / pa, cw, cw / pa, (0, 0, ctx.sw, ctx.sh), dead=0.10,
                              sigma=0.45, hold=0.4, jump=0.55, track=cfg.track)
        notes.append(f"talk: following the active speaker among {len(mt)} faces")
    else:
        cx, cy, cw, _ = _face_target_window(ctx, mt[0], W, H)
    plan.panels = [Panel("main", (0, 0, W, H), cx, cy, cw, 1.0)]
    plan.bg = "dark"
    return plan


def _plan_duo(ctx, plan, tracks, notes):
    cfg, W, H, n = ctx.cfg, ctx.W, ctx.H, ctx.n
    mt = main_tracks(tracks, ctx.va.n, ctx.sw)[:2]
    mt = sorted(mt, key=lambda t: float(np.median([f.cx for _, f in t.obs])))
    ph = H // 2
    spk = _speaker_series(ctx, mt)
    panels = []
    shared_fw = float(np.median([f.w for t in mt for _, f in t.obs]))        # same framing for both people
    for j, t in enumerate(mt):
        cx, cy, cw, b = _face_target_window(ctx, t, W, ph, face_frac=0.34, eye_y=0.40, min_zoom=0.7, fw_fixed=shared_fw)
        g = np.array([1.0 if s == t.id else 0.0 for s in spk])
        gf = smooth_scalar(ctx.va.times, g, n, ctx.fps, sigma_s=0.25)
        panels.append(Panel(f"face{j}", (0, j * ph, W, ph), cx, cy, cw, 0.5, glow=gf))
    plan.panels = panels
    plan.bg = "dark"
    plan.decor = [(0, ph - 2, W, 4, (20, 20, 20), 1.0)]
    plan.caption_y = 0.5 * H                                    # captions on the seam, clear of both faces
    plan.hook_y = 0.13 * H
    notes.append("duo: stacked faces, ring follows the active speaker")
    return plan


# --------------------------------------------------------------------------- effects wiring
def attach_effects(plan: Plan, zoom, shake):
    """zoom: (n_out,) factors >= 1; shake: (dx, dy) in canvas px per OUTPUT frame."""
    plan.zoom, plan.shake = zoom, shake
    return plan


# --------------------------------------------------------------------------- compositor
def _round_mask(w, h, r, ss=4):
    import cv2
    m = np.zeros((h * ss, w * ss), np.uint8)
    r = int(min(r, w / 2, h / 2) * ss)
    cv2.rectangle(m, (r, 0), (w * ss - r - 1, h * ss - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w * ss - 1, h * ss - r - 1), 255, -1)
    for (cx, cy) in ((r, r), (w * ss - r - 1, r), (r, h * ss - r - 1), (w * ss - r - 1, h * ss - r - 1)):
        cv2.circle(m, (cx, cy), r, 255, -1)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0


def warp_window(src, cx, cy, cw, dw, dh):
    """Sub-pixel crop of the window centred (cx, cy) of width cw (source px) resampled to dw x dh."""
    import cv2
    ch = cw * dh / dw
    x0, y0 = cx - cw / 2, cy - ch / 2
    s = dw / cw
    if s < 0.8:                                                  # area-average first: bilinear alone aliases
        H, W = src.shape[:2]
        ix0, iy0 = max(0, int(np.floor(x0)) - 1), max(0, int(np.floor(y0)) - 1)
        ix1, iy1 = min(W, int(np.ceil(x0 + cw)) + 1), min(H, int(np.ceil(y0 + ch)) + 1)
        roi = src[iy0:iy1, ix0:ix1]
        r = min(1.0, s * 1.25)
        rw, rh = max(2, int(round(roi.shape[1] * r))), max(2, int(round(roi.shape[0] * r)))
        roi = cv2.resize(roi, (rw, rh), interpolation=cv2.INTER_AREA)
        rx, ry = rw / (ix1 - ix0), rh / (iy1 - iy0)
        s2x, s2y = dw / (cw * rx), dh / (ch * ry)
        xl, yl = (x0 - ix0) * rx, (y0 - iy0) * ry                # window's top-left in the shrunk ROI (edge coords)
        M = np.array([[s2x, 0, -xl * s2x + 0.5 * s2x - 0.5],
                      [0, s2y, -yl * s2y + 0.5 * s2y - 0.5]], dtype=np.float64)
        return cv2.warpAffine(roi, M, (dw, dh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    M = np.array([[s, 0, -x0 * s + 0.5 * s - 0.5], [0, s, -y0 * s + 0.5 * s - 0.5]], dtype=np.float64)
    flag = cv2.INTER_CUBIC if s > 2.5 else cv2.INTER_LINEAR
    return cv2.warpAffine(src, M, (dw, dh), flags=flag, borderMode=cv2.BORDER_REPLICATE)


def hide_rect(frame, rect):
    """Paint over `rect` (x0,y0,x1,y1 px) by diffusing the surrounding pixels (tiny-resolution inpaint)."""
    import cv2
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in rect]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return frame
    pad = int(0.25 * max(x1 - x0, y1 - y0))
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    f = 6
    roi = frame[Y0:Y1, X0:X1]
    small = cv2.resize(roi, (max(4, (X1 - X0) // f), max(4, (Y1 - Y0) // f)), interpolation=cv2.INTER_AREA)
    sx, sy = small.shape[1] / (X1 - X0), small.shape[0] / (Y1 - Y0)
    mask = np.zeros(small.shape[:2], np.uint8)
    mask[int((y0 - Y0) * sy):int(np.ceil((y1 - Y0) * sy)) + 1, int((x0 - X0) * sx):int(np.ceil((x1 - X0) * sx)) + 1] = 255
    inp = cv2.inpaint(small, mask, 3, cv2.INPAINT_TELEA)
    big = cv2.GaussianBlur(cv2.resize(inp, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_CUBIC), (0, 0), 3)
    # feathered edge so the patch does not read as a hard rectangle
    fe = max(3, int(0.06 * min(x1 - x0, y1 - y0)))
    a = np.zeros((Y1 - Y0, X1 - X0), np.float32)
    a[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = 1.0
    a = cv2.GaussianBlur(a, (0, 0), fe / 2.0)
    a = np.clip(a * 1.6 - 0.1, 0, 1)[..., None]
    out = frame.copy()
    reg = out[Y0:Y1, X0:X1]
    out[Y0:Y1, X0:X1] = (big.astype(np.float32) * a + reg.astype(np.float32) * (1 - a)).astype(np.uint8)
    return out


class Compositor:
    """compose(frame, src_i, out_i) -> canvas.  Thread-safe (read-only state, per-call buffers)."""

    def __init__(self, plan: Plan, sw: int, sh: int, accent=(60, 220, 255)):
        import cv2
        self.plan, self.sw, self.sh = plan, sw, sh
        self.n_src = plan.n
        W, H = plan.W, plan.H
        self.zoom = plan.zoom if plan.zoom is not None else np.ones(1)
        self.sdx, self.sdy = plan.shake if plan.shake is not None else (np.zeros(1), np.zeros(1))
        # static background
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        top, bot = np.array([26, 22, 20], np.float32), np.array([8, 7, 7], np.float32)
        self.dark = np.broadcast_to(top * (1 - yy) + bot * yy, (H, W, 3)).astype(np.uint8).copy()
        # per-panel overlays
        self.masks, self.rings, self.shadows = {}, {}, {}
        for i, p in enumerate(plan.panels):
            x, y, w, h = p.dst
            if p.radius:
                self.masks[i] = _round_mask(w, h, p.radius)
            if p.border:
                b = p.border
                self.rings[i] = _round_mask(w + 2 * b, h + 2 * b, p.radius + b if p.radius else 0)
            if p.shadow:
                m = max(24, w // 8)
                big = np.zeros((h + 2 * m, w + 2 * m), np.float32)
                big[m:m + h, m:m + w] = self.masks[i][..., 0] if i in self.masks else 1.0
                big = cv2.GaussianBlur(big, (0, 0), m / 2.2)
                self.shadows[i] = (big[..., None] * 0.55, m)
        self.accent = accent

    # ------------------------------------------------------------------
    def _bg(self, frame):
        import cv2
        W, H = self.plan.W, self.plan.H
        if self.plan.bg != "blur":
            return self.dark.copy()
        sh, sw = frame.shape[:2]
        cwb = min(sw, int(round(sh * W / H)))
        x0 = (sw - cwb) // 2
        small = cv2.resize(frame[:, x0:x0 + cwb], (max(8, W // 14), max(8, H // 14)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 2.2)
        big = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
        return cv2.convertScaleAbs(big, alpha=0.55, beta=-3)

    def _blend(self, canvas, patch, dst, alpha):
        x, y, w, h = dst
        X0, Y0, X1, Y1 = max(0, x), max(0, y), min(canvas.shape[1], x + w), min(canvas.shape[0], y + h)
        if X1 <= X0 or Y1 <= Y0:
            return
        roi = canvas[Y0:Y1, X0:X1].astype(np.float32)
        a = alpha[Y0 - y:Y1 - y, X0 - x:X1 - x]
        p = patch[Y0 - y:Y1 - y, X0 - x:X1 - x].astype(np.float32)
        canvas[Y0:Y1, X0:X1] = (p * a + roi * (1 - a)).astype(np.uint8)

    def _adaptive_patch(self, frame, panel, si, zoom, sdx, sdy):
        """Render one adaptive crop window at its panel destination size."""
        p = panel
        x, y, w, h = p.dst
        zw = p.zoomable
        z = 1.0 + (zoom - 1.0) * zw
        cw = float(p.cw[si]) / z
        b = p.bounds or (0, 0, self.sw, self.sh)
        cw = min(cw, b[2] - b[0], (b[3] - b[1]) * w / h)
        ch = cw * h / w
        cx = float(p.cx[si]) + sdx * zw * cw / w
        cy = float(p.cy[si]) + sdy * zw * cw / w
        cx = min(max(cx, b[0] + cw / 2), b[2] - cw / 2)
        cy = min(max(cy, b[1] + ch / 2), b[3] - ch / 2)
        src = frame
        if p.hide is not None:
            rx0, ry0, rx1, ry1 = p.hide
            if cx + cw / 2 > rx0 and cx - cw / 2 < rx1 and cy + ch / 2 > ry0 and cy - ch / 2 < ry1:
                src = hide_rect(frame, p.hide)
        return warp_window(src, cx, cy, cw, w, h)

    def _compose_adaptive(self, frame, si, zoom, sdx, sdy):
        import cv2
        a = self.plan.adaptive
        W, H = self.plan.W, self.plan.H
        canvas = self.dark.copy()
        mode = int(a["mode"][si])
        if mode == 2 and a["duo_panels"]:
            for tid in a["duo_ids"]:
                panel = a["duo_panels"].get(tid)
                if panel is None:
                    continue
                x, y, w, h = panel.dst
                patch = self._adaptive_patch(frame, panel, si, zoom, sdx, sdy)
                canvas[y:y + h, x:x + w] = patch
            return canvas

        if mode == 1:
            tid = int(a["solo_id"][si])
            panel = a["solo_panels"].get(tid)
            if panel is not None:
                new_patch = self._adaptive_patch(frame, panel, si, zoom, sdx, sdy)
                old_id = int(a["transition_from"][si])
                alpha = float(a["transition_alpha"][si])
                old_panel = a["solo_panels"].get(old_id)
                if old_panel is not None and alpha < 0.999:
                    old_patch = self._adaptive_patch(frame, old_panel, si, zoom, sdx, sdy)
                    new_patch = cv2.addWeighted(old_patch, 1.0 - alpha, new_patch, alpha, 0.0)
                canvas[:, :] = new_patch
                return canvas

        wide = a["wide"]
        canvas[:, :] = self._adaptive_patch(frame, wide, si, zoom, sdx, sdy)
        return canvas

    def compose(self, frame, src_i, out_i):
        import cv2
        plan = self.plan
        W, H = plan.W, plan.H
        si = min(max(0, src_i), self.n_src - 1)
        oi = min(max(0, out_i), len(self.zoom) - 1)
        zoom = float(self.zoom[oi])
        sdx = float(self.sdx[min(oi, len(self.sdx) - 1)])
        sdy = float(self.sdy[min(oi, len(self.sdy) - 1)])
        if plan.adaptive is not None:
            return self._compose_adaptive(frame, si, zoom, sdx, sdy)
        canvas = self._bg(frame) if plan.bg == "blur" else self.dark.copy()
        hidden = None
        for i, p in enumerate(plan.panels):
            x, y, w, h = p.dst
            zw = p.zoomable
            z = 1.0 + (zoom - 1.0) * zw
            cw = float(p.cw[si]) / z
            b = p.bounds or (0, 0, self.sw, self.sh)
            cw = min(cw, b[2] - b[0], (b[3] - b[1]) * w / h)
            ch = cw * h / w
            cx = float(p.cx[si]) + sdx * zw * cw / w
            cy = float(p.cy[si]) + sdy * zw * cw / w
            cx = min(max(cx, b[0] + cw / 2), b[2] - cw / 2)
            cy = min(max(cy, b[1] + ch / 2), b[3] - ch / 2)
            src = frame
            if p.hide is not None:
                rx0, ry0, rx1, ry1 = p.hide
                if cx + cw / 2 > rx0 and cx - cw / 2 < rx1 and cy + ch / 2 > ry0 and cy - ch / 2 < ry1:
                    if hidden is None:
                        hidden = hide_rect(frame, p.hide)
                    src = hidden
            patch = warp_window(src, cx, cy, cw, w, h)
            if i in self.shadows:
                sm, m = self.shadows[i]
                sh_dst = (x - m, y - m + int(0.02 * H), w + 2 * m, h + 2 * m)
                X0, Y0 = max(0, sh_dst[0]), max(0, sh_dst[1])
                X1, Y1 = min(W, sh_dst[0] + sh_dst[2]), min(H, sh_dst[1] + sh_dst[3])
                if X1 > X0 and Y1 > Y0:
                    a = sm[Y0 - sh_dst[1]:Y1 - sh_dst[1], X0 - sh_dst[0]:X1 - sh_dst[0]]
                    canvas[Y0:Y1, X0:X1] = (canvas[Y0:Y1, X0:X1].astype(np.float32) * (1 - a)).astype(np.uint8)
            if i in self.rings:
                bd = p.border
                solid = np.empty((h + 2 * bd, w + 2 * bd, 3), np.uint8)
                solid[:] = p.border_color
                self._blend(canvas, solid, (x - bd, y - bd, w + 2 * bd, h + 2 * bd), self.rings[i])
            if i in self.masks:
                self._blend(canvas, patch, (x, y, w, h), self.masks[i])
            else:
                canvas[y:y + h, x:x + w] = patch
            if p.glow is not None and p.glow[si] > 0.04:
                a = float(p.glow[si]) * 0.9
                t = max(4, int(W * 0.007))
                for (rx, ry, rw_, rh_) in ((x, y, w, t), (x, y + h - t, w, t), (x, y, t, h), (x + w - t, y, t, h)):
                    roi = canvas[ry:ry + rh_, rx:rx + rw_]
                    col = np.array(p.glow_color, np.float32)
                    canvas[ry:ry + rh_, rx:rx + rw_] = (roi * (1 - a) + col * a).astype(np.uint8)
        for (dx, dy, dw_, dh_, col, a) in plan.decor:
            roi = canvas[dy:dy + dh_, dx:dx + dw_]
            canvas[dy:dy + dh_, dx:dx + dw_] = (roi * (1 - a) + np.array(col, np.float32) * a).astype(np.uint8)
        return canvas


# --------------------------------------------------------------------------- speech helper
def speech_from_audio(audio, n_samples, fps, sr=48000):
    """Per-visual-sample voice activity 0..1 from clip audio (stereo or mono float)."""
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 2:
        a = a.mean(1)
    hop = max(1, int(sr / fps))
    m = len(a) // hop
    if m < 2:
        return np.ones(n_samples)
    env = np.sqrt((a[: m * hop].reshape(m, hop) ** 2).mean(1))
    thr = max(1e-4, 0.35 * float(np.percentile(env, 90)))
    act = smooth((env > thr).astype(np.float64), 3)
    return resample(act, np.arange(m) / fps, np.arange(n_samples) / fps)
