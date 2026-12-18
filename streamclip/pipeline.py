"""Orchestration: find moments (analyse) and turn them into finished clips (render + deliver).

`Engine.analyse()` and `Engine.render_moments()` are used by every mode: VOD, live segments, analyze-only,
re-render from moments.json, exact clip.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import deliver as dl
from . import hype
from .audio import AudioFeatures, analyze_audio_stream, decode_audio
from .chat import chat_features, fetch_vod_chat
from .faces import detect_facecam, manual_cam, parse_cam_rect
from .llm import LLM, _fmt_words, mine_chunks, score_candidates
from .media import (AudioTrackUnavailable, grab_frames, get_info, local_source, platform_of, probe, section_source, url_source)
from .render import ClipSpec, probe_output, render_clip
from .speech import (Transcriber, apply_profanity, load_keywords, mark_emphasis)
from .util import (DiskCache, clamp, dumps, hms_to_sec, log, sec_to_hms, stable_hash, truthy, warn)
from .visual import analyze_clip, visual_hype

AUDIO_FIELDS = ["db", "burst", "loud", "flux", "hf", "voice", "pitch_hz", "pitch_up", "laugh", "scream", "event",
                "speech", "excite", "silent"]


@dataclass
class Analysis:
    t0: float                                   # absolute source time of analysis-time 0
    dur: float
    sig: hype.Signals
    cands: list
    chosen: list
    notes: list = field(default_factory=list)


def heat_signal(info, start, n):
    hm = (info or {}).get("heatmap")
    if not hm:
        return None
    arr = np.zeros(int((info.get("duration") or 0) + 2), dtype=np.float32)
    for b in hm:
        arr[int(b["start_time"]):int(math.ceil(b["end_time"]))] = b["value"]
    out = arr[int(start):int(start) + n]
    if len(out) < n:
        out = np.pad(out, (0, n - len(out)))
    return out if out.max() > 0 else None


def _save_audio(af: AudioFeatures, path):
    np.savez_compressed(path, hop=af.hop, **{k: getattr(af, k) for k in AUDIO_FIELDS})


def _load_audio(path):
    try:
        z = np.load(path)
        af = AudioFeatures(hop=float(z["hop"]), n=len(z["excite"]), **{k: z[k] for k in AUDIO_FIELDS})
        return af
    except Exception:
        return None


class Engine:
    def __init__(self, cfg, work, out=None, llm=None):
        self.cfg = cfg
        self.work = Path(work)
        self.out = Path(out or cfg.out)
        self.work.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.cache = DiskCache(self.work / "cache")
        self.models = self.work / "models"
        self.llm = llm if llm is not None else LLM.from_config(cfg)
        self._tr = None
        self.cam_state = {}                      # key -> cam dict | None
        self.delivered = []
        if cfg.keywords:
            n = load_keywords(cfg.keywords)
            log(f"loaded {n} extra keywords")
        log(f"LLM: {self.llm.name}")

    # ------------------------------------------------------------------ helpers
    @property
    def tr(self):
        if self._tr is None:
            self._tr = Transcriber(self.cfg.whisper_model, self.cfg.language, self.cfg.translate,
                                   speech_engine=self.cfg.speech_engine, cohere_model=self.cfg.cohere_model)
        return self._tr

    def _events_on(self, dur):
        e = self.cfg.events
        return e == "on" or (e == "auto" and dur <= 4 * 3600)

    # ------------------------------------------------------------------ signals
    def audio_features(self, src, t0, dur, key):
        k = stable_hash("audio", key, int(t0), int(dur), self._events_on(dur))
        path = self.work / "cache" / f"{k}.npz"
        if path.exists():
            af = _load_audio(path)
            if af is not None:
                log("audio features: cache hit")
                return af
        t = time.time()
        af = analyze_audio_stream(src, ss=t0, dur=dur, use_events=self._events_on(dur), models_dir=self.models)
        log(f"audio analysed ({dur / 60:.0f} min in {time.time() - t:.0f}s, events {'on' if af.event.any() else 'off'})")
        try:
            _save_audio(af, path)
        except Exception as e:
            warn("audio cache write failed:", str(e)[:80])
        return af

    def deep_transcript(self, src, t0, dur, key):
        # Key cached transcripts by the resolved provider too, so changing available API secrets
        # (or switching from local Whisper to a cloud ASR engine) cannot silently reuse old text.
        engine = self.tr.engine_label
        k = stable_hash("deep", key, int(t0), int(dur), self.cfg.whisper_model, self.cfg.language,
                        self.cfg.translate, self.cfg.speech_engine, self.cfg.cohere_model, engine)
        hit = self.cache.get(k)
        if hit:
            log(f"transcript: cache hit ({len(hit['words'])} words)")
            return hit["words"]
        log(f"transcribing the whole range ({dur / 60:.0f} min) with {self.tr.engine_label} ...")
        x = decode_audio(src, ss=t0, dur=dur)
        tr = self.tr.transcribe_chunks(x, chunk_s=600, overlap_s=5)
        self.cache.put(k, {"words": tr.words, "language": tr.language})
        return tr.words

    def want_deep(self, dur, have_chat):
        d = self.cfg.deep
        if d == "on" or self.cfg.prompt:
            return True
        if d == "off":
            return False
        return self.cfg.niche != "gaming" and not have_chat and dur <= 2 * 3600

    # ------------------------------------------------------------------ analysis
    def analyse(self, src, t0, dur, msgs=None, heat=None, label="vod", min_score=0.0, key="", k=None, quiet=False) -> Analysis:
        cfg = self.cfg
        n = int(dur)
        k = k or cfg.num_clips
        notes = []
        af = self.audio_features(src, t0, dur, key or src.label)
        chat_f = None
        if msgs and cfg.chat:
            chat_f = chat_features(msgs, n, lag=None if cfg.chat_lag < 0 else cfg.chat_lag, audio_sec=af.sec("excite"))
            if chat_f is not None:
                notes.append(f"chat: {chat_f.n_msgs} msgs, lag {chat_f.lag:.0f}s (match {chat_f.lag_strength:.2f})")
        deep_words, text_curve = None, None
        if self.want_deep(dur, chat_f is not None):
            try:
                deep_words = self.deep_transcript(src, t0, dur, key or src.label)
                text_curve = hype.text_curve(deep_words, n)
                notes.append(f"deep transcript: {len(deep_words)} words")
            except Exception as e:
                warn("deep transcription failed:", str(e)[:160])
        sig = hype.build_signals(n, audio=af, chat=chat_f, heat=heat if cfg.heatmap else None, text=text_curve,
                                 niche=cfg.niche)
        notes.append("signals: " + ", ".join(f"{k_} {w:.2f}" for k_, w in sig.weights.items()))
        n_cands = cfg.candidates or int(clamp(3 * k + 3, 8, 30))
        cands = hype.build_candidates(sig, cfg, n_cands, n)
        if self.llm.available and deep_words:
            mined = self._mine(deep_words, n)
            if mined:
                cands = hype.merge_mined(cands, mined, sig, n)
                notes.append(f"LLM transcript mining added {sum(c['source'] == 'llm-mine' for c in cands)} moments")
        cands.sort(key=lambda c: -c["sig"] - (0.3 if c.get("llm_score") else 0))
        n_deep = min(len(cands), int(clamp((3 if self.llm.available else 2) * k + 3, 6, 24)))
        deep = cands[:n_deep]
        log(f"[{label}] {len(cands)} candidate moments, deep-analysing the best {len(deep)}")
        # -- transcripts
        for i, c in enumerate(deep, 1):
            words = deep_words
            if words is None:
                try:
                    x = decode_audio(src, ss=t0 + c["win_start"], dur=c["win_end"] - c["win_start"])
                    words = self.tr.transcribe(x, offset=c["win_start"]).words
                except Exception as e:
                    warn(f"transcription of moment {i} failed:", str(e)[:120])
                    words = []
            hype.attach_transcript(c, words, cfg, n)
        # -- cheap visual evidence for the leading candidates
        if cfg.visual and cfg.niche != "podcast":
            lead = sorted(deep, key=lambda c: -(c["sig"] + (c.get("text_f") or {}).get("hype", 0) * 0.3))[:max(4, 2 * k)]
            for c in lead:
                try:
                    va = analyze_clip(src, t0 + c["start"], min(70.0, c["dur"]), need_faces=False, fps=3)
                    c["visual"] = 10 * visual_hype(va)
                except Exception as e:
                    warn("visual analysis skipped:", str(e)[:100])
                    break
        # -- LLM
        if self.llm.available:
            t = time.time()
            score_candidates(self.llm, deep, cfg)
            scored = sum(1 for c in deep if "llm" in c)
            notes.append(f"LLM scored {scored}/{len(deep)} moments in {time.time() - t:.0f}s")
            for c in deep:
                if "llm" in c:
                    hype.apply_llm_bounds(c, c.get("all_words") or deep_words or [], cfg, n)
        for c in deep:
            pen = 0.10 if (c["start"] < 60 and t0 < 1) else 0.0
            hype.final_score(c, cfg, self.llm.available, range_start_pen=pen)
        chosen = hype.select_moments(deep, k, cfg.min_gap, max(min_score, cfg.min_score))
        for i, c in enumerate(chosen):
            hype.fill_texts(c, cfg, i)
        an = Analysis(t0, dur, sig, deep, chosen, notes)
        for line in notes:
            log(f"[{label}] {line}")
        return an

    def _mine(self, words, n):
        chunks, step = [], 480
        for a in range(0, n, step):
            b = min(n, a + step + 30)
            txt = _fmt_words(words, a, b)
            if len(txt.split()) > 40:
                chunks.append({"t0": a, "t1": b, "text": txt})
        try:
            return mine_chunks(self.llm, chunks, self.cfg)
        except Exception as e:
            warn("LLM mining failed:", str(e)[:120])
            return []

    # ------------------------------------------------------------------ facecam
    def find_cam(self, src, times, key=""):
        cfg = self.cfg
        if cfg.facecam == "none":
            return None
        # Podcast and IRL use full-frame speaker switching by default. Treating a
        # normal camera shot as a game-style webcam overlay would cause bad splits.
        # Users can still force a webcam with facecam=corner or cam_rect.
        if cfg.niche in ("podcast", "irl") and cfg.facecam == "auto" and not cfg.cam_rect:
            return None
        k = key or src.label
        if k in self.cam_state:
            return self.cam_state[k]
        cam = parse_cam_rect(cfg.cam_rect)
        if cam is None:
            w, h, _ = src.dims
            if cfg.facecam != "auto":
                cam = manual_cam(cfg.facecam, cfg.cam_size, w, h)
            else:
                try:
                    frames = grab_frames(src, times, width=960)
                    frames = [f for f in frames if f is not None]
                    cam = detect_facecam(frames, self.models, backend=cfg.face_detector)
                except Exception as e:
                    warn("facecam detection failed:", str(e)[:120])
                    cam = None
                if cam:
                    log(f"facecam found at {tuple(round(v, 2) for v in cam['rect'])} ({cam['hits']}/{cam['frames']} frames)")
                else:
                    log("no facecam detected")
        if cam:                                  # only remember successes: a missed detection is retried next time
            self.cam_state[k] = cam
        return cam

    # ------------------------------------------------------------------ rendering
    def spec_for(self, c, t0, name, words_override=None):
        cfg = self.cfg
        a, b = c["start"], c["end"]
        words = words_override if words_override is not None else [
            dict(w, s=max(0.0, w["s"] - a), e=min(b - a, w["e"] - a)) for w in c.get("words", []) if w["e"] > a and w["s"] < b]
        if cfg.emphasize:
            words = mark_emphasis(words, extra=c.get("emphasis"))
        words, bleeps = apply_profanity(words, cfg.profanity)
        hook = c.get("hook") or ""
        excite = None
        return ClipSpec(t0 + a, t0 + b, name=name, words=words, hook=hook, title=c.get("title", ""), bleeps=bleeps,
                        excite=excite, seed=int(c.get("id", 0)))

    def render_moments(self, get_src, chosen, t0, label, sig=None, url_key=""):
        """get_src(abs_start, abs_end) -> iterable of Sources (tried in order).  -> list of result dicts."""
        cfg = self.cfg
        results = []
        for rank, c in enumerate(sorted(chosen, key=lambda c: -c["final"]), 1):
            tag = f"{label}_{rank:02d}_{sec_to_hms(t0 + c['start']).replace(':', '')}"
            name = f"clip_{tag}"
            spec = self.spec_for(c, t0, name)
            if sig is not None:
                a, b = int(c["start"]), int(math.ceil(c["end"]))
                spec.excite = [float(v) for v in sig.fused[a:b]]
            out = self.out / f"{name}.mp4"
            log(f"[{label}] clip #{rank}: {spec.dur:.0f}s  score {c.get('final', 0):.2f}  hook '{c.get('hook', '')}'")
            info, err = None, ""
            for src in get_src(spec.t0, spec.t1):
                try:
                    cam = self.find_cam(src, self._cam_times(spec.t0, spec.t1), key=url_key or src.label)
                    info = render_clip(src, spec, cfg, cam, out, self.work / "render", models_dir=self.models)
                    break
                except Exception as e:
                    err = str(e)[-400:]
                    warn(f"[{label}] render with this source failed: {err}")
                finally:
                    src.close()
            if info is None:
                log(f"[{label}] clip #{rank} FAILED")
                continue
            info.update(rank=rank, score=c.get("final", 0), hook=c.get("hook", ""), title=c.get("title", ""),
                        tags=c.get("tags", []), why=c.get("why", []), start_abs=spec.t0, end_abs=spec.t1,
                        description=c.get("description", ""))
            info["probe"] = probe_output(out)
            dl.deliver(info, cfg, source_url=cfg.url)
            self.delivered.append(info)
            results.append(info)
            dl.write_manifest(self.out, self.delivered)               # always current, even if a later clip fails
        return results

    @staticmethod
    def _cam_times(t0, t1):
        d = t1 - t0
        return [t0 + d * f for f in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)]


# --------------------------------------------------------------------------- source resolution
def resolve_input(cfg, work):
    """-> dict(local, plat, info, duration, src_factory)"""
    local = os.path.exists(cfg.url)
    plat = "local" if local else platform_of(cfg.url)
    info = None if local else get_info(cfg.url, plat)
    duration = (info or {}).get("duration")
    if local and not duration:
        duration = probe(cfg.url)["dur"]
    h = 1440 if int(cfg.resolution) == 1440 else 1080
    return dict(local=local, plat=plat, info=info, duration=duration, h=h)


def make_get_src(cfg, work, r):
    """Factory for `get_src(abs_start, abs_end)` generators: direct stream first, downloaded section as fallback."""
    local, plat, h = r["local"], r["plat"], r["h"]

    def get_src(s, e):
        if local:
            yield local_source(cfg.url)
            return
        try:
            yield url_source(cfg.url, plat, h, cfg.audio_language)
        except AudioTrackUnavailable:
            raise
        except Exception as ex:
            log("direct stream failed:", str(ex)[-200:])
        yield section_source(cfg.url, plat, s, e, work, f"{int(s)}", h, cfg.audio_language)
    return get_src


# --------------------------------------------------------------------------- modes
def run_vod(cfg, work, analyze_only=False):
    eng = Engine(cfg, work)
    r = resolve_input(cfg, work)
    duration = r["duration"]
    start = hms_to_sec(cfg.start) or 0.0
    end = hms_to_sec(cfg.end) or duration
    if not end:
        raise RuntimeError("could not read the video length - give an end time")
    end = min(end, duration) if duration else end
    if end - start < (2 if cfg.exact else 15):
        raise RuntimeError("the selected range is too short")
    log(f"range {sec_to_hms(start)} -> {sec_to_hms(end)} ({(end - start) / 60:.1f} min)")
    get_src = make_get_src(cfg, work, r)

    if cfg.exact:
        return run_exact(cfg, eng, get_src, start, end)

    src = None
    for s in get_src(start, end):
        src = s
        break
    dur = end - start
    msgs = None
    if cfg.chat and r["plat"] in ("youtube", "twitch"):
        msgs = fetch_vod_chat(cfg.url, start, end)
    heat = heat_signal(r["info"], start, int(dur)) if r["info"] else None
    log(f"signals: audio yes, chat {'yes' if msgs else 'no'}, most-replayed {'yes' if heat is not None else 'no'}")
    an = eng.analyse(src, start, dur, msgs=msgs, heat=heat, label="vod", key=cfg.url)
    write_moments(cfg, eng, an, start, cfg.url)
    if analyze_only:
        log(f"analysis done: {len(an.chosen)} moments -> {eng.out / 'moments.json'}")
        return an
    results = eng.render_moments(get_src, an.chosen, start, "vod", an.sig, url_key=cfg.url)
    write_report(cfg, eng, an, results, start)
    log(f"done: {len(results)} clips")
    return an


def run_exact(cfg, eng, get_src, start, end):
    """Render exactly [start, end] as one clip (transcribe for captions, LLM only for hook/title)."""
    log("exact mode: rendering the selected range as one clip")
    src = next(iter(get_src(start, end)))
    dur = end - start
    x = decode_audio(src, ss=start, dur=dur)
    words = eng.tr.transcribe(x).words
    c = dict(id=0, start=0.0, end=dur, dur=dur, peak=dur / 2, final=1.0, words=words, text=" ".join(w["w"] for w in words),
             why=["exact range"])
    if eng.llm.available and words:
        c.update(win_start=0.0, win_end=dur, audio=0, chat=0, laugh=0, sig=0.5, source="exact")
        score_candidates(eng.llm, [c], cfg)
        for k in ("start_s", "end_s"):                       # the range is fixed - ignore proposed boundaries
            (c.get("llm") or {}).pop(k, None)
    hype.fill_texts(c, cfg, 0)
    res = eng.render_moments(get_src, [c], start, "exact")
    return res


def run_rerender(cfg, work):
    """Re-render moments from a moments.json of an earlier run (new style / layout / captions) without re-analysis."""
    path = Path(cfg.moments or Path(cfg.out) / "moments.json")
    if not path.exists():
        raise RuntimeError(f"moments file not found: {path} (run mode=analyze or vod first, or pass --moments)")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not cfg.url:
        cfg.url = data.get("url", "")
    eng = Engine(cfg, work)
    r = resolve_input(cfg, work)
    ranks = {int(x) for x in re.findall(r"\d+", str(cfg.pick))} if cfg.pick else None
    items = [m for m in data["moments"] if ranks is None or m["rank"] in ranks]
    if not items:
        raise RuntimeError("no moments match --pick")
    get_src = make_get_src(cfg, work, r)
    t0 = float(data.get("t0", 0.0))
    chosen = []
    for m in items:
        c = dict(m)
        c.setdefault("id", m["rank"])
        c["final"] = m.get("score", 0.5)
        chosen.append(c)
    log(f"re-rendering {len(chosen)} moments")
    res = eng.render_moments(get_src, chosen, t0, "re")
    return res


def run_preview(cfg, work):
    from .selftest import run_preview_impl
    return run_preview_impl(cfg, work)


# --------------------------------------------------------------------------- moments.json + report
def moment_record(c, rank, t0):
    keep = ("id", "start", "end", "dur", "peak", "sig", "final", "audio", "chat", "laugh", "heat", "visual", "source",
            "hook", "title", "tags", "description", "emphasis", "why", "text")
    d = {k: c[k] for k in keep if k in c}
    d["rank"] = rank
    d["score"] = c.get("final", 0)
    d["start_abs"] = t0 + c["start"]
    d["end_abs"] = t0 + c["end"]
    d["words"] = c.get("words", [])
    d["llm"] = {k: v for k, v in (c.get("llm") or {}).items() if k in ("score", "reason", "complete", "dims")}
    return d


def write_moments(cfg, eng, an: Analysis, t0, url):
    recs = [moment_record(c, i, t0) for i, c in enumerate(sorted(an.chosen, key=lambda c: -c["final"]), 1)]
    allc = [moment_record(c, 0, t0) for c in sorted(an.cands, key=lambda c: -c.get("final", 0))]
    data = {"url": url, "t0": t0, "dur": an.dur, "niche": cfg.niche, "notes": an.notes, "moments": recs,
            "all_candidates": allc, "weights": an.sig.weights}
    (eng.out / "moments.json").write_text(dumps(data, indent=1), encoding="utf-8")
    return data


def write_report(cfg, eng, an: Analysis, results, t0):
    try:
        from .report import write_html_report
        write_html_report(eng.out / "report.html", cfg, an, results, t0)
    except Exception as e:
        warn("report failed:", str(e)[:150])
