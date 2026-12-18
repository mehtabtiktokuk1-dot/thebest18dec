"""Clip renderer: analyse -> plan layout -> edit audio -> composite frames -> encode.

   source --ffmpeg(raw BGR)--> compositor (threads) --raw BGR--> ffmpeg(grade, sharpen, captions, x264) -> mp4
   source --ffmpeg(PCM)-----> numpy edit (jump cuts, bleeps, sfx, music) --WAV--> ffmpeg (compress, 2-pass loudnorm)
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import audiofx, fx, layouts
from .audio import analyze_audio
from .captions import ass_filter, build_ass
from .media import Source, decode_frames, video_encode_args, handbrake_post_encode
from .util import ASSETS, SR, cpu_count, log, truthy, warn
from .visual import analyze_clip

SR_OUT = audiofx.SR_OUT


@dataclass
class ClipSpec:
    t0: float                                   # absolute source seconds
    t1: float
    name: str = "clip"
    words: list = field(default_factory=list)   # [{"w","s","e","emph"?}] relative to t0
    hook: str = ""
    title: str = ""
    bleeps: list = field(default_factory=list)  # relative (s, e) ranges to bleep
    excite: list = None                         # optional per-second excitement of the clip (0..1)
    seed: int = 0

    @property
    def dur(self):
        return self.t1 - self.t0


# --------------------------------------------------------------------------- settings
def resolve_fps(cfg, src_fps):
    f = str(cfg.fps).strip().lower()
    if f in ("30", "60"):
        return float(min(int(f), round(src_fps))) if src_fps >= 24 else float(src_fps)
    src = src_fps if src_fps > 1 else 30.0
    cap = 60.0 if (cpu_count() >= 4 and src >= 50) else 30.0
    for std in (60.0, 50.0, 30.0, 25.0, 24.0):
        if abs(src - std) < 0.6 or abs(src - std * 1000 / 1001) < 0.3:
            src = std
            break
    return float(min(src, cap))


def resolve_flag(v, style_default=False):
    s = str(v).lower()
    if s in ("on", "true", "1", "yes"):
        return True
    if s in ("off", "false", "0", "no"):
        return False
    return style_default


# Grades run on YUV 4:2:0 (cheap).  Only "cinematic" needs RGB curves and therefore costs more.
GRADES = {
    "none": "",
    "clean": "eq=contrast=1.03:saturation=1.06",
    "pop": "eq=contrast=1.08:saturation=1.24:gamma=0.98",
    "cinematic": "eq=contrast=1.06:saturation=0.93:gamma=1.02,vignette=PI/6.5",
}
CINEMATIC_CURVES = "curves=r='0/0.015 0.5/0.5 1/0.975':b='0/0.035 0.5/0.52 1/0.985'"
TO_YUV = "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+bicubic,format=yuv420p"


def grade_name(cfg):
    g = str(cfg.grade)
    if g == "auto":
        g = {"hype": "pop", "clean": "clean", "podcast": "clean", "cinematic": "cinematic"}.get(cfg.style, "clean")
    return g


def video_chain(cfg, ass_path=None):
    """ffmpeg filter chain (list) applied to the raw BGR canvas.  RGB -> YUV happens exactly once, with an explicit
    BT.709 matrix, so colours match what players expect."""
    g = grade_name(cfg)
    chain = []
    if g == "cinematic":
        chain += ["format=gbrp", CINEMATIC_CURVES]                 # tint in RGB, then convert once
    chain.append(TO_YUV)
    if GRADES.get(g):
        chain.append(GRADES[g])
    sh = float(cfg.sharpen or 0)
    if sh > 0.01:
        chain.append(f"unsharp=5:5:{min(1.2, sh * 1.6):.2f}:3:3:0")
    if ass_path:
        chain.append(ass_filter(ass_path))
    return chain


# --------------------------------------------------------------------------- jump cuts
def plan_cuts(words, dur, audio, mode):
    """Keep-ranges (clip-relative seconds) that trim long pauses between words; None when nothing to do."""
    if mode not in ("light", "medium") or len(words) < 6:
        return None
    thr, target = (0.9, 0.45) if mode == "light" else (0.55, 0.28)
    mono = np.asarray(audio, dtype=np.float32).mean(1) if audio.ndim == 2 else np.asarray(audio, dtype=np.float32)
    env = audiofx.voice_envelope(audio, SR_OUT, 40)
    hop = 0.04
    ref = float(np.percentile(env, 85)) + 1e-6 if len(env) else 1.0

    def dead(a, b):
        seg = env[int(a / hop): int(b / hop) + 1]
        return len(seg) == 0 or float(seg.max()) < 0.35 * ref
    ws = sorted(words, key=lambda w: w["s"])
    keep, cur = [], 0.0
    removed = 0.0
    for a, b in zip(ws[:-1], ws[1:]):
        gap = b["s"] - a["e"]
        if gap > thr and dead(a["e"] + 0.1, b["s"] - 0.1):
            end, nxt = a["e"] + target / 2, b["s"] - target / 2
            if nxt - end > 0.2:
                keep.append((cur, end))
                cur = nxt
                removed += nxt - end
    keep.append((cur, dur))
    if not removed or removed > 0.35 * dur or len(keep) < 2:
        return None
    return keep


def out_to_src_frames(mapping, n_out, fps):
    """For each output frame the source frame index (via the audio keep mapping)."""
    idx = np.empty(n_out, dtype=np.int64)
    k = 0
    for j in range(n_out):
        t = (j + 0.5) / fps
        while k + 1 < len(mapping) and t >= mapping[k + 1][2]:
            k += 1
        s0, s1, d0 = mapping[k]
        ts = min(s1, s0 + max(0.0, t - d0))
        idx[j] = int(ts * fps)
    return idx


# --------------------------------------------------------------------------- audio
def mono16k(audio):
    m = np.asarray(audio, dtype=np.float32)
    if m.ndim == 2:
        m = m.mean(1)
    n = len(m) // 3 * 3
    m = np.convolve(m[:n], np.ones(3, np.float32) / 3, "same")[::3]
    return m


def prepare_audio(src, spec: ClipSpec, cfg, workdir: Path, hint_music=None):
    """-> dict(audio, mapping, wav, events, words, excite, bleeps)  (all times on the OUTPUT timeline)."""
    audio = audiofx.load_audio(src, spec.t0, spec.dur)
    dur = len(audio) / SR_OUT
    if spec.bleeps and cfg.profanity == "bleep":
        audio = audiofx.bleep(audio, spec.bleeps)
    audio_src = audio
    af = None
    try:
        af = analyze_audio(mono16k(audio), use_events=False)
    except Exception as e:                                         # analysis is only used for fx timing
        warn("clip audio analysis skipped:", str(e)[:80])
    excite = list(spec.excite) if spec.excite is not None else (af.sec("excite").tolist() if af is not None else None)
    mode = str(cfg.tighten)
    keep = plan_cuts(spec.words, dur, audio, mode) if spec.words else None
    mapping = [(0.0, dur, 0.0)]
    words = [dict(w) for w in spec.words]
    cut_times = []
    if keep:
        audio, mapping = audiofx.apply_keep_ranges(audio, keep)
        new_words = []
        for w in words:
            a = audiofx.remap_time(w["s"] + 1e-3, mapping)
            b = audiofx.remap_time(max(w["s"] + 1e-3, w["e"] - 1e-3), mapping)
            if a is None or b is None:
                continue
            w2 = dict(w)
            w2["s"], w2["e"] = a, max(a + 0.05, b)
            new_words.append(w2)
        words = new_words
        cut_times = [d0 for (_, _, d0) in mapping[1:]]
        if excite:                                                 # re-time the excitement curve too
            ex = np.asarray(excite)
            out = []
            for (s0, s1, d0) in mapping:
                out.append(ex[int(s0): int(np.ceil(s1))])
            excite = np.concatenate(out).tolist() if out else excite
        log(f"  jump cuts: {len(keep) - 1} cuts, {dur - len(audio) / SR_OUT:.1f}s removed")
    return dict(audio=audio, audio_src=audio_src, mapping=mapping, words=words, excite=excite, cut_times=cut_times,
                dur_out=len(audio) / SR_OUT, src_dur=dur)


def finish_audio(prep, events, cfg, wav_path, hook_t=0.0, seed=0):
    audio = prep["audio"]
    if events:
        audio = audiofx.mix_sfx(audio, events)
    if cfg.music:
        audio = audiofx.mix_music(audio, cfg.music, cfg.music_db, seed=seed)
    audiofx.write_wav(wav_path, audio)
    return audio


def loudnorm_filter(wav, target, ff="ffmpeg"):
    """Pass 1 of EBU R128 normalisation -> filter string for pass 2 (falls back to dynamic mode)."""
    base = f"loudnorm=I={target}:TP=-1.5:LRA=11"
    try:
        r = subprocess.run([ff, "-hide_banner", "-nostdin", "-i", str(wav), "-af", base + ":print_format=json",
                            "-f", "null", "-"], capture_output=True, text=True, timeout=120)
        m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr, re.S)
        j = json.loads(m.group(0))
        vals = {k: float(j[k]) for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")}
        if vals["input_i"] < -60:                                  # silence
            return None
        return (f"{base}:measured_I={vals['input_i']}:measured_TP={vals['input_tp']}:measured_LRA={vals['input_lra']}"
                f":measured_thresh={vals['input_thresh']}:offset={vals['target_offset']}:linear=true")
    except Exception as e:
        warn("loudnorm pass-1 failed, using single pass:", str(e)[:80])
        return base


# --------------------------------------------------------------------------- encode
def build_encode_cmd(cfg, W, H, fps, wav, out, ass_path, wm_path=None, wm_pos=None):
    chain = video_chain(cfg, ass_path)
    tail = "format=yuv420p"
    cmd = ["ffmpeg", "-y", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", f"{fps:.5f}".rstrip("0").rstrip("."), "-i", "pipe:0", "-i", str(wav)]
    if wm_path:
        cmd += ["-i", str(wm_path)]
        x, y, ww = wm_pos
        fc = (f"[0:v]{','.join(chain)}[v0];[2:v]format=rgba,scale={ww}:-1,colorchannelmixer=aa=0.85[wm];"
              f"[v0][wm]overlay={x}:{y}:format=auto,{tail}[v]")
        cmd += ["-filter_complex", fc, "-map", "[v]"]
    else:
        cmd += ["-vf", ",".join(chain + [tail]), "-map", "0:v"]
    ln = loudnorm_filter(wav, cfg.loudness)
    af = ["highpass=f=60", "acompressor=threshold=-20dB:ratio=2.5:attack=8:release=120:makeup=1.5"]
    if ln:
        af.append(ln)
    af += ["alimiter=limit=0.95:level=disabled", "aresample=48000"]
    cmd += ["-map", "1:a", "-af", ",".join(af)]
    cmd += video_encode_args(cfg, fps)
    cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest", "-r",
            f"{fps:.5f}".rstrip("0").rstrip("."), str(out)]
    return cmd


# --------------------------------------------------------------------------- the renderer
def render_clip(src: Source, spec: ClipSpec, cfg, cam, out_path, workdir, models_dir=None, progress=True):
    """Render one finished vertical clip. -> info dict."""
    T = {}
    t_all = time.time()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    out_path = Path(out_path)
    sw, sh, sfps = src.dims
    fps = resolve_fps(cfg, sfps)
    W, H = layouts.canvas_size(cfg)
    dur = spec.dur
    n_src = int(round(dur * fps))
    cfg_cam = cam if (cam and cfg.facecam != "none") else None

    # -- audio first (needed for speech activity + fx timing)
    t = time.time()
    prep = prepare_audio(src, spec, cfg, workdir)
    T["audio"] = time.time() - t
    n_out = max(1, int(prep["dur_out"] * fps))

    # -- visual analysis of exactly this window
    t = time.time()
    need_faces = cfg.layout not in ("fill", "blur") or cfg_cam is not None
    region = None
    if cfg_cam and cfg.layout not in ("talk", "duo"):
        region = tuple(cfg_cam["rect"])
    va = analyze_clip(src, spec.t0, dur, cam_rect=cfg_cam["rect"] if cfg_cam else None, need_faces=need_faces,
                      face_region=region, models_dir=models_dir, face_detector=cfg.face_detector)
    T["visual"] = time.time() - t
    speech = layouts.speech_from_audio(prep["audio_src"], va.n, va.fps, sr=SR_OUT)
    ctx = layouts.Ctx(cfg, sw, sh, fps, n_src, va, cfg_cam, speech, W, H)
    plan = layouts.plan_layout(ctx)

    # -- effects on the OUTPUT timeline
    style_hype = cfg.style == "hype"
    punch = str(cfg.punch)
    if punch == "auto":
        punch = "medium" if style_hype else "subtle"
    events = fx.choose_events(prep["excite"], prep["words"], prep["dur_out"], hook_secs=cfg.hook_secs if cfg.hook else 0)
    zoom = fx.punch_curve(n_out, fps, events, fx.PUNCH_AMP.get(punch, 0.0))
    if str(cfg.style) == "cinematic":
        zoom = zoom * fx.push_curve(n_out, fps, 0.04)
    if resolve_flag(cfg.jumpcut_zoom, str(cfg.style) == "podcast") and prep["cut_times"]:
        zoom = zoom * fx.jumpcut_zoom(n_out, fps, prep["cut_times"])
    shake_on = resolve_flag(cfg.shake, style_hype)
    big = [(t_, s_) for (t_, s_) in events if s_ >= 0.7]
    shk = fx.shake_curve(n_out, fps, big, amp_px=11.0 * W / 1080, seed=spec.seed) if shake_on else (np.zeros(n_out), np.zeros(n_out))
    layouts.attach_effects(plan, zoom, shk)

    # -- sfx + final audio
    sfx_on = resolve_flag(cfg.sfx, style_hype)
    sfx = []
    if sfx_on:
        if cfg.hook and spec.hook:
            sfx.append({"t": 0.05, "kind": "whoosh", "gain_db": -20})
        for (t_, s_) in events:
            sfx.append({"t": t_, "kind": "hit" if s_ >= 0.7 else "pop", "gain_db": -19 + 4 * s_})
        for t_ in prep["cut_times"][:6]:
            sfx.append({"t": t_, "kind": "pop", "gain_db": -26})
    wav = workdir / f"{spec.name}.wav"
    finish_audio(prep, sfx, cfg, wav, seed=spec.seed)

    # -- captions
    ass_path = None
    if (cfg.captions and prep["words"]) or (cfg.hook and spec.hook) or cfg.handle or str(cfg.progress_bar).lower() in ("on", "true"):
        words = prep["words"] if cfg.captions else []
        ass_text = build_ass(words, spec.hook if cfg.hook else "", prep["dur_out"], cfg, layout_info=plan.layout_info())
        ass_path = workdir / f"{spec.name}.ass"
        ass_path.write_text(ass_text, encoding="utf-8")

    # -- watermark
    wm_path = wm_pos = None
    if cfg.watermark and Path(cfg.watermark).exists():
        wm_path = Path(cfg.watermark)
        wm_pos = (int(0.04 * W), int(0.50 * H), int(0.17 * W))

    # -- composite + encode
    cmd = build_encode_cmd(cfg, W, H, fps, wav, out_path, ass_path, wm_path, wm_pos)
    comp = layouts.Compositor(plan, sw, sh, accent=_accent_bgr(cfg))
    need = out_to_src_frames(prep["mapping"], n_out, fps)
    t = time.time()
    _pump(src, spec, cfg, comp, need, n_out, fps, cmd, progress, spec.name)
    T["render"] = time.time() - t
    if getattr(cfg, "post_encode", "off") == "handbrake":
        t_hb = time.time()
        log("HandBrake post-encode selected: high-quality compatibility/compression pass")
        handbrake_post_encode(out_path, quality=18 if int(cfg.resolution) >= 1440 else 19)
        T["handbrake"] = time.time() - t_hb
    T["total"] = time.time() - t_all
    info = dict(path=str(out_path), name=spec.name, dur=prep["dur_out"], fps=fps, w=W, h=H, layout=plan.layout,
                notes=plan.notes, plan=plan.info, events=events, timings={k: round(v, 2) for k, v in T.items()},
                cuts=len(prep["cut_times"]), cam=bool(cfg_cam))
    if cfg.thumbnails:
        info["thumb"] = make_thumbnail(out_path, events, prep["dur_out"])
    return info


def _accent_bgr(cfg):
    h = (cfg.accent or "").lstrip("#")
    if len(h) == 6:
        try:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return (b, g, r)
        except ValueError:
            pass
    return (60, 220, 255)


def _pump(src, spec, cfg, comp, need, n_out, fps, cmd, progress, label):
    """Decode source frames, composite them on a thread pool (order preserved) and pipe them to the encoder."""
    import cv2
    workers = max(1, min(cpu_count(), 6))
    cv2.setNumThreads(1)                                           # parallelism comes from our own worker pool
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    errbuf = []

    import threading

    def drain():
        for line in iter(proc.stderr.readline, b""):
            errbuf.append(line.decode("utf-8", "ignore"))
    th = threading.Thread(target=drain, daemon=True)
    th.start()
    pending = deque()
    done = 0
    last_pct = -1
    ok = True
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            ptr = 0
            max_pending = workers * 3
            frames = decode_frames(src, spec.t0, spec.dur + 0.5, fps=fps)
            for i, fr in enumerate(frames):
                if ptr >= n_out:
                    break
                while ptr < n_out and need[ptr] == i:
                    pending.append(ex.submit(comp.compose, fr, i, ptr))
                    ptr += 1
                while len(pending) >= max_pending:
                    proc.stdin.write(pending.popleft().result().tobytes())
                    done += 1
                if progress:
                    pct = int(100 * (ptr / n_out) // 25) * 25
                    if pct != last_pct and pct > 0:
                        last_pct = pct
                        log(f"  {label}: {pct}%")
            frames.close()
            # source ended early: repeat the last composited frame so audio and video lengths match
            last = None
            while pending:
                last = pending.popleft().result()
                proc.stdin.write(last.tobytes())
                done += 1
            if last is not None:
                while done < n_out:
                    proc.stdin.write(last.tobytes())
                    done += 1
    except BrokenPipeError:
        ok = False
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        rc = proc.wait()
        th.join(timeout=5)
    if rc != 0 or not ok:
        raise RuntimeError("encode failed: " + "".join(errbuf)[-600:])


def make_thumbnail(video, events, dur):
    out = Path(video).with_suffix(".jpg")
    t = (max(events, key=lambda e: e[1])[0] + 0.35) if events else dur * 0.4
    t = min(max(0.5, t), max(0.5, dur - 0.3))
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                        "-q:v", "2", str(out)], capture_output=True)
    return str(out) if r.returncode == 0 and out.exists() else None


def probe_output(path):
    """ffprobe summary for verification / reports."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, text=True)
    j = json.loads(r.stdout or "{}")
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in j.get("streams", []) if s.get("codec_type") == "audio"), {})
    return dict(w=v.get("width"), h=v.get("height"), codec=v.get("codec_name"), pix_fmt=v.get("pix_fmt"),
                fps=v.get("r_frame_rate"), color_space=v.get("color_space"), dur=float(j.get("format", {}).get("duration", 0)),
                acodec=a.get("codec_name"), sr=a.get("sample_rate"), size=int(j.get("format", {}).get("size", 0)))
