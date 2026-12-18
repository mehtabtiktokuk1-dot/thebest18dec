"""`--mode selftest` (end-to-end check on synthetic media, no network), `--mode doctor` (environment report) and
`--mode preview` (check facecam detection + layout on a real stream)."""
from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .util import FONTS_DIR, cpu_count, hms_to_sec, log, warn


# --------------------------------------------------------------------------- doctor
def _ffmpeg_has(kind, name):
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", f"-{kind}"], capture_output=True, text=True, timeout=30)
        return bool(re.search(rf"\s{re.escape(name)}\s", r.stdout))
    except Exception:
        return False


def doctor(cfg, work):
    rows = []

    def row(name, ok, detail="", level="fail"):
        rows.append((name, "ok" if ok else level, detail))

    ff = shutil.which("ffmpeg")
    ver = ""
    if ff:
        ver = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    row("ffmpeg", bool(ff), ver)
    row("ffprobe", bool(shutil.which("ffprobe")))
    for f in ("ass", "unsharp", "eq", "loudnorm", "alimiter", "acompressor", "scale"):
        row(f"ffmpeg filter {f}", _ffmpeg_has("filters", f), "" if _ffmpeg_has("filters", f) else "captions/audio need it")
    row("encoder libx264", _ffmpeg_has("encoders", "libx264"))
    for m in ("numpy", "cv2", "requests"):
        try:
            importlib.import_module(m)
            row(f"python {m}", True)
        except Exception as e:
            row(f"python {m}", False, str(e)[:80])
    for m, why in (("faster_whisper", "speech recognition fallback (captions)"), ("mediapipe", "additional face landmarks/detection"),
                   ("absl", "MediaPipe runtime dependency"), ("flatbuffers", "MediaPipe Tasks runtime"),
                   ("onnxruntime", "audio-event model"), ("chat_downloader", "chat signal"),
                   ("yt_dlp", "downloading from YouTube/Twitch"), ("streamlink", "recording Twitch/Kick live")):
        try:
            importlib.import_module(m)
            row(f"python {m}", True, why)
        except Exception:
            row(f"python {m}", False, f"missing - {why}", level="warn")
    row("yt-dlp binary", bool(shutil.which("yt-dlp")), "", level="warn")
    row("HandBrakeCLI", bool(shutil.which("HandBrakeCLI") or shutil.which("handbrakecli")),
        "optional second-pass encoder; FFmpeg remains primary", level="warn")
    fonts = sorted(p.name for p in Path(FONTS_DIR).glob("*") if p.suffix.lower() in (".ttf", ".otf"))
    row("bundled caption fonts", len(fonts) >= 3, ", ".join(fonts))
    try:
        from .faces import detect_faces
        import cv2
        d = detect_faces(np.zeros((200, 200, 3), np.uint8), Path(work) / "models")
        has_mp = False
        try:
            importlib.import_module("mediapipe")
            has_mp = True
        except Exception:
            pass
        row("face detector", True, ("YuNet + MediaPipe ensemble" if has_mp else "YuNet / Haar fallback"), level="warn")
    except Exception as e:
        row("face detector", False, str(e)[:80])
    from .llm import LLM
    llm = LLM.from_config(cfg)
    row("LLM", llm.available, llm.name if llm.available else "none configured - signals + text rules only (set COHERE_API_KEY etc.)",
        level="warn")
    row("YouTube cookies", os.path.isfile(os.getenv("COOKIES_FILE", "cookies.txt")), "helps against 'sign in to confirm you're not a bot'", level="warn")
    row("GitHub release upload", bool(shutil.which("gh") and os.getenv("GH_TOKEN")), "only inside Actions", level="warn")
    try:
        du = shutil.disk_usage(work)
        row("free disk", du.free > 3e9, f"{du.free / 1e9:.1f} GB", level="warn")
    except Exception:
        pass
    row("CPU", True, f"{cpu_count()} threads")
    width = max(len(r[0]) for r in rows)
    bad = 0
    for name, st, detail in rows:
        mark = {"ok": "  ok  ", "warn": " warn ", "fail": " FAIL "}[st]
        bad += st == "fail"
        print(f"[{mark}] {name.ljust(width)}  {detail}")
    print(f"\n{bad} blocking problem(s)." if bad else "\nNo blocking problems.")
    return bad


def _yunet_present(work):
    return any(Path(work, "models").glob("*yunet*")) or any((Path(__file__).resolve().parent.parent / "models").glob("*yunet*"))


# --------------------------------------------------------------------------- selftest
def _words_from_segs(segs, t0, t1):
    vocab = "no way this is insane did you see that I can't believe it let's go that was crazy bro".split()
    ws, k = [], 0
    for a, b in segs:
        if b < t0 or a > t1:
            continue
        a, b = max(a, t0), min(b, t1)
        m = max(2, int((b - a) / 0.38))
        step = (b - a) / m
        for i in range(m):
            ws.append({"w": vocab[k % len(vocab)], "s": a - t0 + i * step, "e": a - t0 + (i + 1) * step - 0.04})
            k += 1
    if len(ws) > 4:
        ws[3]["w"], ws[3]["emph"] = "INSANE", True
    return ws


def _loudness(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)
    return float(m[-1]) if m else None


def selftest(cfg, work):
    """-> number of failed checks."""
    from .config import build_config
    from .faces import detect_faces
    from .media import local_source, grab_frames
    from .render import ClipSpec, probe_output, render_clip
    from .synth import make_game_video, make_podcast_video
    from . import hype
    from .audio import analyze_audio_stream
    from .faces import detect_facecam

    work = Path(work) / "selftest"
    work.mkdir(parents=True, exist_ok=True)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")

    t0 = time.time()
    log("selftest: generating synthetic gameplay + webcam and a two-person podcast ...")
    game = work / "game.mp4"
    pod = work / "podcast.mp4"
    gm = make_game_video(game, dur=15.0, work=work)
    pm = make_podcast_video(pod, dur=12.0, work=work)
    gsrc, psrc = local_source(game), local_source(pod)

    # 1. hype detection finds the planted burst
    af = analyze_audio_stream(gsrc, ss=0, dur=15.0, use_events=False)
    sig = hype.build_signals(15, audio=af, niche="gaming")
    peaks = hype.find_peaks(sig.fused, 1, 5)
    check("hype detection finds the planted loud moment", peaks and abs(peaks[0][0] - gm["burst_at"]) <= 3.5,
          f"peak at {peaks[0][0] if peaks else None}s, planted {gm['burst_at']:.1f}s")

    # 2. facecam detection
    frames = [f for f in grab_frames(gsrc, [1, 3, 5, 7, 9, 11], width=960) if f is not None]
    cam = detect_facecam(frames, Path(work).parent / "models")
    ok = False
    if cam:
        r, g = cam["rect"], gm["cam_rect"]
        ix = max(0, min(r[2], g[2]) - max(r[0], g[0])) * max(0, min(r[3], g[3]) - max(r[1], g[1]))
        un = (r[2] - r[0]) * (r[3] - r[1]) + (g[2] - g[0]) * (g[3] - g[1]) - ix
        ok = ix / un > 0.75
        detail = f"IoU {ix / un:.2f}"
    else:
        detail = "no facecam found"
    check("facecam detection", ok, detail)

    def one(name, src, args, t0_, t1_, segs, cam_, hook, expect_layout=None, niche_args=()):
        c = build_config(list(niche_args) + ["--out", str(out), "--work", str(work)] + args, env={})
        spec = ClipSpec(t0_, t1_, name=name, words=_words_from_segs(segs, t0_, t1_), hook=hook)
        info = render_clip(src, spec, c, cam_, out / f"{name}.mp4", work, models_dir=Path(work).parent / "models", progress=False)
        pr = probe_output(info["path"])
        W = int(c.resolution)
        check(f"{name}: output is {W}x{int(W * 16 / 9 / 2) * 2} h264 + aac", pr["w"] == W and pr["codec"] == "h264" and pr["acodec"] == "aac",
              f"{pr['w']}x{pr['h']} {pr['codec']}/{pr['acodec']}")
        check(f"{name}: duration matches the plan", abs(pr["dur"] - info["dur"]) < 0.4 and info["dur"] <= (t1_ - t0_) + 0.3,
              f"{pr['dur']:.2f}s (planned {info['dur']:.2f}s from {t1_ - t0_:.1f}s)")
        if expect_layout:
            check(f"{name}: layout = {expect_layout}", info["layout"] == expect_layout, info["layout"])
        return info

    info = one("selftest_gaming_split", gsrc, [], 1.0, 12.0, gm["segs"], cam, "NO WAY THAT JUST HAPPENED", "split")
    lufs = _loudness(info["path"])
    check("loudness normalised to target", lufs is not None and abs(lufs - cfg.loudness) < 1.6, f"{lufs} LUFS (target {cfg.loudness})")
    one("selftest_gaming_pip", gsrc, ["--layout", "pip"], 1.0, 9.0, gm["segs"], cam, "PIP LAYOUT", "pip")
    one("selftest_gaming_nocam", gsrc, ["--facecam", "none", "--layout", "fill"], 1.0, 9.0, gm["segs"], None, "FULLSCREEN CROP")
    one("selftest_podcast_duo", psrc, ["--niche", "podcast"], 0.5, 10.5, pm["a_segs"] + pm["b_segs"], None,
        "TWO PEOPLE ONE FRAME", "duo")
    one("selftest_letterbox_4x5", gsrc, ["--layout", "letterbox", "--facecam", "none"], 1.0, 8.0, gm["segs"], None, "CLASSIC 4:5")

    bad = sum(1 for _, ok, _ in results if not ok)
    print(f"\nselftest finished in {time.time() - t0:.0f}s: {len(results) - bad}/{len(results)} checks passed")
    print(f"sample clips are in {out}/ - download two or three and check the look.")
    return bad


# --------------------------------------------------------------------------- preview (real stream)
def run_preview_impl(cfg, work):
    import cv2
    from . import deliver as dl
    from .faces import detect_facecam, manual_cam, parse_cam_rect
    from .media import grab_frames
    from .pipeline import Engine, make_get_src, resolve_input
    from .render import ClipSpec, render_clip

    eng = Engine(cfg, work)
    r = resolve_input(cfg, work)
    live = bool((r["info"] or {}).get("is_live"))
    ss = hms_to_sec(cfg.start)
    ss = 0.0 if live else (ss if ss is not None else min(120.0, (r["duration"] or 200) / 3))
    get_src = make_get_src(cfg, work, r)
    src = next(iter(get_src(ss, ss + 20)))
    log(f"preview: reading the source at {ss:.0f}s ...")
    times = [ss + d for d in (1, 3, 5, 7, 9, 11)]
    frames = [f for f in grab_frames(src, times, width=1280) if f is not None]
    if not frames:
        raise RuntimeError("could not read frames from the source")
    w, h, _ = src.dims
    cam = parse_cam_rect(cfg.cam_rect)
    if cam is None and cfg.facecam not in ("auto", "none"):
        cam = manual_cam(cfg.facecam, cfg.cam_size, w, h)
    if cam is None and cfg.facecam == "auto":
        cam = detect_facecam(frames, eng.models)
    img = frames[0].copy()
    H, W = img.shape[:2]
    if cam:
        x0, y0, x1, y1 = cam["rect"]
        cv2.rectangle(img, (int(x0 * W), int(y0 * H)), (int(x1 * W), int(y1 * H)), (0, 255, 0), max(3, W // 250))
        if cam.get("face"):
            cv2.circle(img, (int(cam["face"][0] * W), int(cam["face"][1] * H)), max(6, W // 120), (0, 0, 255), -1)
    label = f"facecam {'FOUND' if cam else 'NOT FOUND'}   {w}x{h}   layout={cfg.layout}"
    cv2.putText(img, label, (30, 70), cv2.FONT_HERSHEY_SIMPLEX, W / 900, (0, 0, 0), 8)
    cv2.putText(img, label, (30, 70), cv2.FONT_HERSHEY_SIMPLEX, W / 900, (255, 255, 255), 3)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    png = out / "preview_detection.png"
    cv2.imwrite(str(png), img)
    dl.deliver_file(png, "facecam detection preview")
    demo = "THIS IS A PREVIEW OF YOUR LAYOUT AND CAPTIONS WITH THE STYLE YOU PICKED".split()
    words = [{"w": x, "s": 0.4 + i * 0.5, "e": 0.4 + i * 0.5 + 0.45} for i, x in enumerate(demo)]
    words[3]["emph"] = True
    spec = ClipSpec(ss, ss + 10, name="preview_clip", words=words, hook="THIS IS HOW YOUR HOOK LOOKS")
    info = render_clip(src, spec, cfg, cam, out / "preview_clip.mp4", Path(work) / "render", models_dir=eng.models)
    dl.deliver_file(out / "preview_clip.mp4", "preview clip")
    log(f"preview done: layout chosen = {info['layout']} ({'; '.join(info['notes'])})")
    log("download preview_detection.png and preview_clip.mp4 from the run's artifacts / release")
    src.close()
    return info
