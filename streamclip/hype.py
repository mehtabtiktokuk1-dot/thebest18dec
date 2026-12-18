"""Moment selection: fuse every signal into a per-second 'hype' curve, turn peaks into adaptive clip windows,
refine boundaries with the transcript, blend in LLM / text / visual evidence and pick a diverse top-N.

Timeline convention: every time in this module is "analysis time" T = seconds since the start of the analysed
range (the pipeline adds the range offset when talking to the source).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .speech import (fallback_hook, fallback_title, keyword_score, snap_to_pauses, text_features, text_of, words_in)
from .util import clamp, log, noisy_or, rank_norm, robust_z, smooth, squash

# component weights per niche (renormalised over the components that exist)
NICHE_WEIGHTS = {
    "gaming":  dict(audio=0.34, chat=0.30, heat=0.10, text=0.08, visual=0.18),
    "irl":     dict(audio=0.30, chat=0.26, heat=0.10, text=0.24, visual=0.10),
    "podcast": dict(audio=0.20, chat=0.12, heat=0.12, text=0.52, visual=0.04),
    "general": dict(audio=0.30, chat=0.20, heat=0.12, text=0.30, visual=0.08),
}


@dataclass
class Signals:
    n: int
    parts: dict = field(default_factory=dict)       # name -> per-second 0..1 arrays
    fused: np.ndarray = None
    weights: dict = field(default_factory=dict)
    audio: object = None                            # AudioFeatures
    chat_lag: float = 0.0
    chat_lag_strength: float = 0.0
    notes: list = field(default_factory=list)

    def at(self, name, a, b):
        v = self.parts.get(name)
        if v is None or len(v) == 0:
            return 0.0
        a, b = int(max(0, a)), int(min(len(v), np.ceil(b)))
        return float(np.max(v[a:b])) if b > a else 0.0

    def mean(self, name, a, b):
        v = self.parts.get(name)
        if v is None or len(v) == 0:
            return 0.0
        a, b = int(max(0, a)), int(min(len(v), np.ceil(b)))
        return float(np.mean(v[a:b])) if b > a else 0.0


# --------------------------------------------------------------------------- stage 1
def _fit(v, n):
    v = np.asarray(v, dtype=np.float64)
    if len(v) >= n:
        return v[:n]
    return np.concatenate([v, np.zeros(n - len(v))])


def norm01(v, absolute=0.5):
    """Blend of the absolute level and the within-range outlier-ness so quiet streams still get peaks while loud
    streams do not turn everything into a 'moment'."""
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return v
    z = squash(np.maximum(robust_z(v), 0) / 3.0)
    return np.clip(absolute * np.clip(v, 0, 1) + (1 - absolute) * z, 0, 1)


def build_signals(n, audio=None, chat=None, heat=None, text=None, visual=None, niche="gaming") -> Signals:
    """audio: AudioFeatures | chat: ChatFeatures | heat/text/visual: per-second arrays (or None)."""
    sig = Signals(n=n, audio=audio)
    if audio is not None:
        ex = _fit(audio.sec("excite"), n)
        sig.parts["audio"] = norm01(ex, 0.5)
        sig.parts["laugh"] = np.clip(_fit(audio.sec("laugh"), n), 0, 1)
        sig.parts["voice"] = np.clip(_fit(audio.sec("speech"), n), 0, 1)
    if chat is not None:
        sig.parts["chat"] = norm01(_fit(chat.score, n), 0.4)
        sig.parts["chat_laugh"] = np.clip(_fit(chat.laugh, n), 0, 1)
        sig.chat_lag, sig.chat_lag_strength = chat.lag, chat.lag_strength
    if heat is not None:
        sig.parts["heat"] = np.clip(_fit(heat, n), 0, 1)
    if text is not None:
        sig.parts["text"] = np.clip(_fit(text, n), 0, 1)
    if visual is not None:
        sig.parts["visual"] = np.clip(_fit(visual, n), 0, 1)
    w = dict(NICHE_WEIGHTS.get(niche, NICHE_WEIGHTS["general"]))
    present = {k: w[k] for k in w if k in sig.parts}
    tot = sum(present.values()) or 1.0
    sig.weights = {k: v / tot for k, v in present.items()}
    if present:
        mean = sum(sig.parts[k] * sig.weights[k] for k in sig.weights)
        nor = noisy_or([sig.parts[k] for k in sig.weights], [min(1.0, 1.6 * sig.weights[k] + 0.15) for k in sig.weights])
        fused = 0.6 * mean + 0.4 * nor
        # laughter (audio or chat) is almost always worth a look
        lau = np.maximum(sig.parts.get("laugh", 0), sig.parts.get("chat_laugh", 0))
        fused = np.maximum(fused, 0.8 * np.asarray(lau) * np.maximum(fused, 0.35))
        sig.fused = np.clip(fused, 0, 1)
    else:
        sig.fused = np.zeros(n)
    return sig


def find_peaks(sig_curve, count, min_gap, skip_head=0.0, skip_tail=0.0, sigma=2.0):
    """Greedy non-maximum suppression over the smoothed curve -> [(t, value)] best first."""
    h = smooth(sig_curve, int(sigma * 2 + 1))
    n = len(h)
    lo, hi = int(skip_head), n - int(skip_tail)
    work = h.copy()
    work[:lo] = -1
    work[max(lo, hi):] = -1
    out = []
    while len(out) < count:
        i = int(np.argmax(work))
        if work[i] <= 0:
            break
        out.append((float(i), float(h[i])))
        work[max(0, int(i - min_gap)): int(i + min_gap) + 1] = -1
    return out


# --------------------------------------------------------------------------- windows
def clip_window(h, p, n, cfg):
    """Adaptive [start, end] around peak `p`: core = where the hype stays high, plus set-up and reaction."""
    L0 = float(cfg.clip_len)
    mn = float(cfg.min_len) or max(12.0, 0.5 * L0)
    mx = float(cfg.max_len) or min(90.0, 1.6 * L0)
    p = int(clamp(p, 0, n - 1))
    if cfg.length_mode == "fixed":
        a, b = p - 0.40 * L0, p + 0.60 * L0
    else:
        hs = smooth(h, 3)
        floor = float(np.median(hs))
        thr = floor + 0.45 * (hs[p] - floor)
        i = p
        while i > 0 and (p - i) < 0.5 * mx and hs[i - 1] >= thr:
            i -= 1
        j, dips = p, 0
        while j < n - 1 and (j - p) < 0.6 * mx:
            if hs[j + 1] >= thr:
                dips = 0
            else:
                dips += 1
                if dips > 3:
                    break
            j += 1
        j -= dips
        a, b = i - max(5.0, 0.22 * L0), j + max(4.0, 0.18 * L0)
        want = max(mn, 0.8 * L0)
        if b - a < want:
            need = want - (b - a)
            a, b = a - 0.45 * need, b + 0.55 * need
        if b - a > mx:
            a = max(a, p - 0.45 * mx)
            b = min(b, a + mx)
    a, b = max(0.0, a), min(float(n), b)
    floor_len = min(L0, float(n)) if cfg.length_mode == "fixed" else mn
    if b - a < floor_len:                                  # clipped by the range edges: shift instead of shrink
        if a <= 0:
            b = min(float(n), a + floor_len)
        else:
            a = max(0.0, b - floor_len)
    return float(a), float(b)


def build_candidates(sig: Signals, cfg, count, n):
    peaks = find_peaks(sig.fused, count, max(8.0, 0.4 * cfg.min_gap), skip_head=cfg.skip_intro, skip_tail=cfg.skip_outro)
    cands = []
    for k, (p, v) in enumerate(peaks):
        a, b = clip_window(sig.fused, int(p), n, cfg)
        cands.append(new_candidate(k, p, a, b, sig, n))
    return cands


def new_candidate(cid, peak, a, b, sig: Signals, n, source="signal"):
    c = dict(id=cid, peak=float(peak), start=float(a), end=float(b), source=source)
    set_window(c, sig, n)
    return c


def set_window(c, sig, n, pad=6.0):
    a, b = c["start"], c["end"]
    c["dur"] = b - a
    c["win_start"], c["win_end"] = max(0.0, a - pad), min(float(n), b + pad)
    pk0, pk1 = max(a, c["peak"] - 4), min(b, c["peak"] + 5)
    f = sig.fused if sig.fused is not None else np.zeros(n)
    i0, i1, j0, j1 = int(pk0), int(np.ceil(pk1)), int(a), int(np.ceil(b))
    c["sig"] = float(0.65 * (f[i0:i1].max() if i1 > i0 else 0) + 0.35 * (f[j0:j1].mean() if j1 > j0 else 0))
    c["audio"] = 10 * sig.at("audio", pk0, pk1)
    c["chat"] = 10 * sig.at("chat", pk0, pk1)
    c["laugh"] = 10 * max(sig.at("laugh", pk0, pk1), sig.at("chat_laugh", pk0, pk1))
    c["heat"] = 10 * sig.at("heat", pk0, pk1)
    c["visual"] = 10 * sig.mean("visual", a, b)
    c["voice"] = sig.mean("voice", a, b)


# --------------------------------------------------------------------------- stage 2 (transcript, LLM, scoring)
def text_curve(words, n, win=10.0, stride=2):
    """Per-second 'something is being said' score from the whole transcript (deep mode)."""
    if not words:
        return np.zeros(n)
    starts = np.array([w["s"] for w in words])
    xs = np.arange(0, n, stride)
    vals = np.zeros(len(xs))
    for k, t in enumerate(xs):
        i0, i1 = np.searchsorted(starts, t - win / 2), np.searchsorted(starts, t + win / 2)
        if i1 - i0 < 3:
            continue
        vals[k] = text_features(words[i0:i1], t - win / 2, t + win / 2)["hype"]
    return np.clip(np.interp(np.arange(n), xs, vals), 0, 1)


def attach_transcript(c, words, cfg, n):
    """Give the candidate its words, snap the boundaries to pauses and compute text features."""
    ws = words_in(words, c["win_start"] - 1, c["win_end"] + 1)
    c["all_words"] = ws
    if ws and cfg.snap and cfg.length_mode != "fixed":
        a, b = snap_to_pauses(ws, c["start"], c["end"], tol=3.0, min_len=float(cfg.min_len) or 8.0,
                              max_len=float(cfg.max_len) or 120.0)
        c["start"], c["end"] = a, b
    c["words"] = [dict(w) for w in words_in(ws, c["start"], c["end"])]
    c["text"] = text_of(c["words"])
    c["text_f"] = text_features(c["words"], c["start"], c["end"]) if c["words"] else None
    c["dur"] = c["end"] - c["start"]


def apply_llm_bounds(c, words, cfg, n):
    """If the LLM proposed better boundaries (validated by llm.py) use them, then re-snap them to word edges."""
    li = c.get("llm") or {}
    if "start_s" in li and "end_s" in li and cfg.length_mode != "fixed":
        a, b = float(li["start_s"]), float(li["end_s"])
        a, b = max(0.0, a), min(float(n), b)
        ws = words_in(words, a - 4, b + 4)
        if ws:
            a, b = snap_to_pauses(ws, a, b, tol=1.5, min_len=8.0, max_len=120.0)
        if b - a >= 8.0:
            c["start"], c["end"] = a, b
            c["words"] = [dict(w) for w in words_in(words, a, b)]
            c["text"] = text_of(c["words"])
            c["text_f"] = text_features(c["words"], a, b) if c["words"] else None
            c["dur"] = b - a
            c["bounds_from"] = "llm"


def prompt_match(text, prompt):
    """0..1 share of the user's search terms found in the transcript (used when no LLM is available)."""
    toks = [t for t in re.findall(r"\w+", (prompt or "").lower()) if len(t) > 3]
    if not toks or not text:
        return 0.0
    low = text.lower()
    return float(sum(t in low for t in set(toks)) / len(set(toks)))


def final_score(c, cfg, have_llm, range_start_pen=0.0):
    """Blend all evidence into one 0..1 score + a short human-readable explanation."""
    tf = c.get("text_f") or {}
    text = float(tf.get("hype", 0.0))
    vis = clamp(c.get("visual", 0) / 10.0, 0, 1)
    sig = float(c["sig"])
    llm = c.get("llm_score")
    if llm is not None:
        s = 0.45 * llm + 0.37 * sig + 0.10 * text + 0.08 * vis
    elif tf:
        s = 0.68 * sig + 0.20 * text + 0.12 * vis
    else:
        s = 0.82 * sig + 0.18 * vis
    agree = sum(v > 0.6 for v in (clamp(c.get("audio", 0) / 10, 0, 1), clamp(c.get("chat", 0) / 10, 0, 1),
                                  clamp(c.get("laugh", 0) / 10, 0, 1), text, vis, llm or 0))
    if agree >= 3:
        s += 0.05 + 0.03 * (agree - 3)
    why = []
    if c.get("audio", 0) >= 6:
        why.append("loud/energetic audio")
    if c.get("laugh", 0) >= 5:
        why.append("laughter")
    if c.get("chat", 0) >= 6:
        why.append("chat spike")
    if c.get("heat", 0) >= 6:
        why.append("most-replayed section")
    if text >= 0.5:
        why.append("hype words")
    if vis >= 0.6:
        why.append("high motion")
    if llm is not None and llm >= 0.7:
        why.append("LLM: " + (c["llm"].get("reason") or "strong moment")[:80])
    if tf:
        if tf.get("alert"):
            s *= 0.7
            why.append("(alert/donation text)")
        if tf.get("dead_air", 0) > 0.65 and cfg.niche != "gaming":
            s *= 0.75
            why.append("(mostly silence)")
    if c.get("llm") and not c["llm"].get("complete", True):
        s *= 0.88
        why.append("(LLM: incomplete story)")
    if llm is not None and llm <= 0.3:
        s *= 0.65
    s *= 1.0 - range_start_pen
    pm = prompt_match(c.get("text", ""), cfg.prompt) if cfg.prompt else 0.0
    if cfg.prompt and not have_llm:
        s = min(1.0, s + 0.25 * pm)
        if pm:
            why.append(f"matches search ({pm:.0%})")
    c["final"] = float(clamp(s, 0, 1))
    c["why"] = why or ["strongest available signal"]
    return c["final"]


def _jaccard(a, b):
    sa, sb = set(a.lower().split()), set(b.lower().split())
    return len(sa & sb) / max(1, len(sa | sb))


def select_moments(cands, k, min_gap, min_score=0.0):
    """Best-first pick with a time gap, no overlap and no repeated content."""
    chosen = []
    for c in sorted(cands, key=lambda c: -c["final"]):
        if c["final"] < min_score:
            continue
        ok = True
        for o in chosen:
            gap = max(c["start"] - o["end"], o["start"] - c["end"])
            ov = min(c["end"], o["end"]) - max(c["start"], o["start"])
            if ov > 2.0 or gap < min_gap * 0.5 and abs(c["peak"] - o["peak"]) < min_gap:
                ok = False
                break
            if (c.get("text") and o.get("text") and len(set(c["text"].lower().split())) >= 12
                    and len(set(o["text"].lower().split())) >= 12 and _jaccard(c["text"], o["text"]) > 0.6):
                ok = False
                break
        if ok:
            chosen.append(c)
        if len(chosen) >= k:
            break
    return sorted(chosen, key=lambda c: -c["final"])


def fill_texts(c, cfg, idx=0):
    """Hook / title / tags: LLM values when present, otherwise offline fallbacks."""
    li = c.get("llm") or {}
    text = c.get("text", "")
    c["hook"] = li.get("hook") or fallback_hook(text, cfg.niche, idx, cfg.prompt)
    c["title"] = li.get("title") or fallback_title(text) or c["hook"]
    c["tags"] = li.get("tags") or []
    c["description"] = li.get("description") or ""
    c["emphasis"] = li.get("emphasis") or []


# --------------------------------------------------------------------------- merging LLM-mined moments (deep mode)
def merge_mined(cands, mined, sig, n):
    """Fold whole-transcript LLM finds into the candidate list: overlapping ones take the LLM's boundaries and
    texts, new ones become candidates of their own."""
    nid = max([c["id"] for c in cands], default=-1) + 1
    for m in mined:
        a, b = float(m["start"]), float(m["end"])
        hit = None
        for c in cands:
            ov = min(b, c["end"]) - max(a, c["start"])
            if ov > 0.4 * min(b - a, c["end"] - c["start"]):
                hit = c
                break
        item = {"score": m["score"] * 10, "hook": m.get("hook", ""), "title": m.get("title", ""),
                "tags": m.get("tags", []), "reason": m.get("reason", ""), "complete": True,
                "start_s": a, "end_s": b, "description": "", "emphasis": []}
        if hit is not None:
            if "llm" not in hit:
                hit["llm"], hit["llm_score"] = item, m["score"]
            continue
        f = sig.fused[int(a):int(np.ceil(b))] if sig.fused is not None else np.zeros(1)
        p = a + (int(np.argmax(f)) if len(f) else (b - a) / 2)
        c = new_candidate(nid, p, a, b, sig, n, source="llm-mine")
        c["llm"], c["llm_score"] = item, m["score"]
        cands.append(c)
        nid += 1
    return cands
