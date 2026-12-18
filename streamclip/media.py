"""Media access: yt-dlp wrappers (with the original anti-bot fallbacks), the `Source` abstraction (URL / local file /
downloaded section), ffprobe helpers, raw frame decoding and encoder detection.

Time convention: every method that takes a time `t` takes ABSOLUTE source seconds (seconds from the start of the
VOD / file).  `Source.origin` is the absolute time that media-time 0 of the underlying file corresponds to (0 for URLs
and whole files, the section start for a downloaded section).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .util import cpu_count, have, log, sh, warn

PAD = 6.0                                        # seconds of context around a downloaded section


def platform_of(url):
    u = str(url).lower()
    if "youtu" in u:
        return "youtube"
    if "twitch.tv" in u:
        return "twitch"
    if "kick.com" in u:
        return "kick"
    return "other"


# --------------------------------------------------------------------------- yt-dlp (with anti-bot fallbacks)
YT_CLIENT_TRIES = [None, "tv", "mweb", "web_safari", "web_embedded"]
_js_ok = None


def ytdlp_base(client=None):
    global _js_ok
    if _js_ok is None:
        try:
            _js_ok = "--js-runtimes" in sh(["yt-dlp", "--help"], check=False).stdout
        except Exception:
            _js_ok = False
    a = ["yt-dlp", "--no-warnings", "--no-playlist", "--ignore-config", "--retries", "10",
         "--fragment-retries", "15", "--socket-timeout", "30", "--geo-bypass"]
    if _js_ok and shutil.which("node"):
        a += ["--js-runtimes", "node"]
    ck = os.getenv("COOKIES_FILE", "cookies.txt")
    if os.path.isfile(ck) and os.path.getsize(ck) > 50:
        a += ["--cookies", ck]
    if os.getenv("PROXY_URL"):
        a += ["--proxy", os.environ["PROXY_URL"]]
    if client:
        a += ["--extractor-args", f"youtube:player_client={client}"]
    return a


def ytdlp(extra, plat, clients=None):
    tries = (clients if clients is not None else YT_CLIENT_TRIES) if plat == "youtube" else [None]
    last = None
    for c in tries:
        r = subprocess.run(ytdlp_base(c) + extra, capture_output=True, text=True)
        if r.returncode == 0:
            return r
        last = r
        err = (r.stderr or "").strip()
        log(f"yt-dlp failed (client={c or 'default'}): {err.splitlines()[-1][:220] if err else '?'}")
        if any(k in err for k in ("Private video", "has been removed", "members-only", "Video unavailable")) \
                and "Sign in" not in err:
            break
    msg = (last.stderr or "")[-800:]
    if "Sign in to confirm" in msg or "bot" in msg.lower():
        msg += ("\n>>> YouTube blocked this server IP as a bot. Fix: add the YT_COOKIES secret "
                "(and/or PROXY_URL). See README section 'YouTube blocks bots'.")
    raise RuntimeError(msg)


def get_info(url, plat):
    try:
        return json.loads(ytdlp(["-J", url], plat).stdout)
    except Exception as e:
        log("info lookup failed:", str(e)[-300:])
        return None


# --------------------------------------------------------------------------- ffprobe
def _hdr_args(headers):
    return ["-headers", "".join(f"{k}: {v}\r\n" for k, v in headers.items())] if headers else []


def probe(path, headers=None):
    """-> {"fps", "dur", "w", "h"} for a local file or URL."""
    r = sh(["ffprobe", "-v", "error"] + _hdr_args(headers) + ["-select_streams", "v:0", "-show_entries",
           "stream=r_frame_rate,avg_frame_rate,width,height:format=duration", "-of", "json", str(path)])
    j = json.loads(r.stdout)
    st = (j.get("streams") or [{}])[0]
    fps = 30.0
    for k in ("avg_frame_rate", "r_frame_rate"):
        try:
            a, b = str(st.get(k, "0/0")).split("/")
            if float(b) > 0 and float(a) / float(b) > 1:
                fps = float(a) / float(b)
                break
        except Exception:
            pass
    return {"fps": fps, "dur": float((j.get("format") or {}).get("duration") or 0),
            "w": int(st.get("width") or 0), "h": int(st.get("height") or 0)}


# --------------------------------------------------------------------------- Source
class Source:
    """A readable video: one or two ffmpeg inputs (video, optional separate audio) + the absolute-time origin."""

    def __init__(self, inputs, origin=0.0, cleanup=None, label=""):
        self.inputs = inputs
        self.origin = float(origin)
        self.cleanup = cleanup
        self.label = label
        self._dims = None

    # ---- ffmpeg input argument builders
    def _args(self, inp, t):
        a = []
        ss = (t - self.origin) if t is not None else 0.0
        if ss > 0:
            a += ["-ss", f"{ss:.3f}"]
        a += _hdr_args(inp.get("headers"))
        u = inp["url"]
        if str(u).startswith("http") and ".m3u8" not in u:
            a += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
        return a + ["-i", str(u)]

    def v_args(self, t):
        return self._args(self.inputs[0], t)

    def a_args(self, t):
        return self._args(self.inputs[-1], t)

    @property
    def separate_audio(self):
        return len(self.inputs) > 1

    @property
    def dims(self):
        """(w, h, fps) of the video."""
        if self._dims is None:
            i0 = self.inputs[0]
            if i0.get("w") and i0.get("h"):
                self._dims = (int(i0["w"]), int(i0["h"]), float(i0.get("fps") or 30))
            else:
                p = probe(i0["url"], i0.get("headers"))
                self._dims = (p["w"], p["h"], p["fps"])
        return self._dims

    def close(self):
        if self.cleanup:
            try:
                self.cleanup()
            except Exception:
                pass


def local_source(path, origin=0.0, cleanup=None):
    return Source([{"url": str(Path(path).resolve()), "headers": None}], origin=origin, cleanup=cleanup,
                  label=Path(path).name)


_DIRECT = {}


class AudioTrackUnavailable(RuntimeError):
    """Raised when a requested online audio language is not available."""


def _normalise_audio_language(language):
    """Validate a BCP-47-like language prefix used by yt-dlp format filters."""
    language = str(language or "auto").strip()
    if language.lower() in ("", "auto", "default", "none"):
        return "auto"
    if not re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", language):
        raise ValueError(f"Invalid audio_language '{language}'. Use a code such as en, en-US, ur, hi, or auto.")
    return language.lower()


def _audio_language_matches(actual, requested):
    actual = str(actual or "").strip().lower()
    requested = _normalise_audio_language(requested)
    return bool(actual and requested != "auto" and (actual == requested or actual.startswith(requested + "-")))


def yt_format_selector(h, audio_language="auto", plat="youtube"):
    """Build a format selector that strictly pins YouTube audio when a language is requested.

    All branches in the language-pinned selector require the requested language. There is deliberately
    no unfiltered /best fallback, because that can silently select an unwanted dub (e.g. Spanish).
    """
    base_video = f"bv*[height<={h}][vcodec!*=av01]"
    fallback_video = f"bv*[height<={h}]"
    language = _normalise_audio_language(audio_language)
    if plat != "youtube" or language == "auto":
        return f"{base_video}+ba/b[height<={h}]/bv*[height<={h}]+ba/b"

    # Prefix matching includes regional variants such as en-US and en-GB.
    audio = f"ba[language^={language}]"
    merged = f"b[height<={h}][language^={language}]"
    return f"{base_video}+{audio}/{merged}/{fallback_video}+{audio}/b[language^={language}]"


def _get_youtube_info_for_language(url, fmt, plat, language, h):
    args = ["-J", "-f", fmt, "-S", f"res:{h},fps,br", url]
    try:
        return json.loads(ytdlp(args, plat).stdout)
    except Exception as first_error:
        if plat != "youtube" or language == "auto":
            raise
        # Some YouTube player clients omit dubbed audio formats. Retry with all player clients,
        # but retain the strict language selector so another language can never be substituted.
        try:
            log(f"Requested audio '{language}' not exposed by the default YouTube player clients; retrying player_client=all")
            return json.loads(ytdlp(args, plat, clients=["all"]).stdout)
        except Exception as second_error:
            raise AudioTrackUnavailable(
                f"Requested YouTube audio track '{language}' was not found or could not be selected. "
                f"No other language was substituted. Choose another Audio track language or set it to 'auto'. "
                f"yt-dlp detail: {str(second_error)[-500:]}"
            ) from second_error


def direct_inputs(url, plat, h, audio_language="auto"):
    """Resolve direct media URL(s), preferring the requested YouTube audio language."""
    language = _normalise_audio_language(audio_language)
    key = (url, h, language)
    hit = _DIRECT.get(key)
    if hit and time.time() - hit[0] < 1500:
        return hit[1]
    fmt = yt_format_selector(h, language, plat)
    if plat == "youtube" and language != "auto":
        j = _get_youtube_info_for_language(url, fmt, plat, language, h)
    else:
        j = json.loads(ytdlp(["-J", "-f", fmt, "-S", f"res:{h},fps,br", url], plat).stdout)
    fs = j.get("requested_formats") or [j]
    ins = [{"url": f["url"], "headers": f.get("http_headers") or j.get("http_headers") or {},
            "w": f.get("width"), "h": f.get("height"), "fps": f.get("fps"), "vcodec": f.get("vcodec"),
            "language": f.get("language"), "format_id": f.get("format_id"), "format_note": f.get("format_note")}
           for f in fs if f.get("url")]
    ins.sort(key=lambda x: x["vcodec"] in (None, "none"))          # video input first, selected audio last
    if not ins:
        if plat == "youtube" and language != "auto":
            raise AudioTrackUnavailable(
                f"yt-dlp did not return a downloadable YouTube format for requested audio '{language}'. "
                "No other language was substituted. Try another audio language or set audio_language=auto."
            )
        raise RuntimeError("no direct stream url")
    if plat == "youtube" and language != "auto":
        # The format selector itself is authoritative; log all available metadata for diagnostics.
        audio = next((x for x in reversed(ins) if x.get("vcodec") in (None, "none")), ins[-1])
        selected = audio.get("language")
        if selected and not _audio_language_matches(selected, language):
            raise AudioTrackUnavailable(
                f"YouTube returned audio language '{selected}' although '{language}' was requested. "
                "The mismatched track was rejected; no other language was substituted."
            )
        log(f"YouTube audio track selected: requested={language}, selected={selected or 'filter-matched (metadata unavailable)'}, format={audio.get('format_id') or '?'}")
    _DIRECT[key] = (time.time(), ins)
    return ins


def url_source(url, plat, h, audio_language="auto"):
    return Source(direct_inputs(url, plat, h, audio_language), origin=0.0, label=url)


def section_source(url, plat, s, e, work, tag, h, audio_language="auto"):
    """Fallback when direct streaming fails: download only [s, e] (plus padding) with yt-dlp."""
    work = Path(work)
    pad = min(PAD, s)
    ds, de = s - pad, e + PAD
    language = _normalise_audio_language(audio_language)
    audio_tag = language.replace("-", "_")
    base = work / f"sec_{tag}_{audio_tag}"
    for old in work.glob(f"sec_{tag}_{audio_tag}.*"):
        old.unlink()
    fmt = yt_format_selector(h, language, plat)
    try:
        section_args = ["--download-sections", f"*{ds:.2f}-{de:.2f}", "--force-keyframes-at-cuts", "-f", fmt, "-S",
               f"res:{h},fps,br", "--merge-output-format", "mkv", "-o", f"{base}.%(ext)s", url]
        if plat == "youtube" and _normalise_audio_language(audio_language) != "auto":
            lang = _normalise_audio_language(audio_language)
            try:
                ytdlp(section_args, plat)
            except Exception:
                log(f"Section download retrying with player_client=all for audio language {lang}")
                try:
                    ytdlp(section_args, plat, clients=["all"])
                except Exception as retry_error:
                    raise AudioTrackUnavailable(
                        f"Requested YouTube audio track '{lang}' was not found or could not be downloaded. "
                        "No other language was substituted. Change audio_language or set it to 'auto'. "
                        f"yt-dlp detail: {str(retry_error)[-400:]}"
                    ) from retry_error
        else:
            ytdlp(section_args, plat)
        f = sorted(work.glob(f"sec_{tag}_{audio_tag}.*"))[0]
        return local_source(f, origin=ds, cleanup=lambda: f.unlink(missing_ok=True))
    except AudioTrackUnavailable:
        raise
    except Exception as ex:
        log("section download failed, trying full download:", str(ex)[-200:])
    full = sorted(work.glob(f"full_{audio_tag}.*"))
    if not full:
        full_args = ["-f", fmt, "-S", f"res:{h},fps,br", "--merge-output-format", "mkv", "-o", str(work / f"full_{audio_tag}.%(ext)s"), url]
        if plat == "youtube" and _normalise_audio_language(audio_language) != "auto":
            lang = _normalise_audio_language(audio_language)
            try:
                ytdlp(full_args, plat)
            except Exception:
                try:
                    ytdlp(full_args, plat, clients=["all"])
                except Exception as retry_error:
                    raise AudioTrackUnavailable(
                        f"Requested YouTube audio track '{lang}' was not found. No other language was substituted. "
                        f"Choose another audio_language or use 'auto'. yt-dlp detail: {str(retry_error)[-400:]}"
                    ) from retry_error
        else:
            ytdlp(full_args, plat)
        full = sorted(work.glob(f"full_{audio_tag}.*"))
    return local_source(full[0], origin=0.0)


# --------------------------------------------------------------------------- frame decoding
def _scale_filter(w, h, src_h, flags="bicubic"):
    mat = "bt709" if (src_h or 1080) >= 720 else "smpte170m"
    sz = f"{w}:{h}:" if w else ""
    return f"scale={sz}in_color_matrix={mat}:in_range=tv:flags={flags}"


def decode_frames(src: Source, t0, dur, fps=None, size=None, flags="bicubic", threads=0):
    """Yield BGR uint8 frames (H, W, 3) from [t0, t0+dur] (absolute seconds).

    fps  -> resample (None keeps the source rate)
    size -> (w, h) scaled output (None keeps native size)
    The generator MUST be exhausted or closed; it cleans up the ffmpeg process itself.
    """
    sw, sh_, _ = src.dims
    w, h = size if size else (sw, sh_)
    vf = []
    if fps:
        vf.append(f"fps={fps}")
    vf.append(_scale_filter(w if size else None, h if size else None, sh_, flags) if size else
              _scale_filter(None, None, sh_, flags))
    vf.append("format=bgr24")
    cmd = ["ffmpeg", "-v", "error", "-nostdin"] + src.v_args(t0) + ["-t", f"{dur:.3f}", "-an", "-sn", "-dn",
           "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "bgr24"]
    if threads:
        cmd += ["-threads", str(threads)]
    cmd += ["pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    n = w * h * 3
    try:
        while True:
            buf = _read_exact(proc.stdout, n)
            if buf is None:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
        proc.wait()


def _read_exact(f, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def grab_frame(src: Source, t, width=None, timeout=90):
    """One BGR frame at absolute time t (optionally downscaled to `width`)."""
    import cv2
    sw, sh_, _ = src.dims
    vf = [_scale_filter(width, -2, sh_) if width else _scale_filter(None, None, sh_), "format=bgr24"]
    w = width or sw
    h = int(round(sh_ * w / sw / 2) * 2) if width else sh_
    cmd = ["ffmpeg", "-v", "error", "-nostdin"] + src.v_args(t) + ["-frames:v", "1", "-an", "-vf", ",".join(vf),
           "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    if len(r.stdout) < w * h * 3:
        return None
    return np.frombuffer(r.stdout[: w * h * 3], np.uint8).reshape(h, w, 3).copy()


def grab_frames(src: Source, times, width=None, workers=4):
    """Frames at many absolute times (parallel seeks; failed ones are dropped, order kept)."""
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        frames = list(ex.map(lambda t: grab_frame(src, t, width), times))
    return [f for f in frames if f is not None]


# --------------------------------------------------------------------------- encoders
_enc_cache = {}


def _enc_ok(args):
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=256x256:d=0.2:r=30", *args,
                            "-frames:v", "3", "-f", "null", "-"], capture_output=True, text=True, timeout=30)
        return r.returncode == 0
    except Exception:
        return False


def detect_encoder(pref="auto"):
    """-> 'x264' | 'nvenc' | 'videotoolbox' (only encoders that really work on this machine)."""
    if pref in _enc_cache:
        return _enc_cache[pref]
    pick = "x264"
    if pref in ("auto", "nvenc") and _enc_ok(["-c:v", "h264_nvenc"]):
        pick = "nvenc"
    elif pref in ("auto", "videotoolbox") and _enc_ok(["-c:v", "h264_videotoolbox"]):
        pick = "videotoolbox"
    elif pref in ("vaapi",):
        warn("vaapi is not supported by the compositor pipeline; using x264")
    _enc_cache[pref] = pick
    return pick


def video_encode_args(cfg, fps):
    """ffmpeg codec args for the chosen quality/encoder (frames arrive as raw BGR from the compositor)."""
    q = cfg.quality
    if q == "auto":
        q = "high" if cpu_count() >= 4 else "fast"
    if q == "standard":
        q = "fast"
    enc = detect_encoder(cfg.encoder)
    gop = ["-g", str(int(round(fps * 2))), "-bf", "2"]
    if enc == "nvenc":
        cq = {"fast": "25", "high": "21", "max": "18"}[q]
        a = ["-c:v", "h264_nvenc", "-preset", "p5" if q != "fast" else "p3", "-rc", "vbr", "-cq", cq, "-b:v", "0"]
    elif enc == "videotoolbox":
        a = ["-c:v", "h264_videotoolbox", "-b:v", {"fast": "10M", "high": "16M", "max": "24M"}[q]]
    else:
        preset, crf = {"fast": ("veryfast", "20"), "high": ("medium", "18"), "max": ("slow", "16")}[q]
        a = ["-c:v", "libx264", "-preset", preset, "-crf", crf, "-profile:v", "high",
             "-maxrate", "18M", "-bufsize", "36M"]
    return a + gop + ["-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
                      "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart"]


def handbrake_post_encode(path, quality=19, preset="medium"):
    """Optional second-pass H.264 compression with HandBrakeCLI.

    FFmpeg remains the primary compositor/renderer because this project pipes frames through a custom
    per-frame layout engine. HandBrake is only used after rendering, when explicitly requested.
    """
    cli = shutil.which("HandBrakeCLI") or shutil.which("handbrakecli")
    if not cli:
        raise RuntimeError("post_encode=handbrake was selected, but HandBrakeCLI is not installed")
    src = Path(path)
    if not src.exists() or src.stat().st_size < 1024:
        raise RuntimeError(f"HandBrake input does not exist or is too small: {src}")
    tmp = src.with_name(src.stem + ".handbrake-tmp.mp4")
    tmp.unlink(missing_ok=True)
    cmd = [cli, "-i", str(src), "-o", str(tmp), "-f", "av_mp4", "-e", "x264", "-q", str(int(quality)),
           "--encoder-preset", str(preset), "-E", "av_aac", "-B", "192", "--crop", "0:0:0:0", "--optimize"]
    log(f"HandBrakeCLI post-encode: x264 RF {quality}, preset {preset}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if result.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 1024:
            detail = (result.stderr or result.stdout or "no diagnostic output")[-900:]
            raise RuntimeError(f"HandBrakeCLI failed (exit {result.returncode}): {detail}")
        # Keep the FFmpeg render intact unless the second-pass output is actually valid and non-empty.
        tmp.replace(src)
        log(f"HandBrake output: {src.stat().st_size / 1e6:.1f} MB")
        return src
    finally:
        tmp.unlink(missing_ok=True)


def require_tools():
    miss = [t for t in ("ffmpeg", "ffprobe") if not have(t)]
    if miss:
        raise SystemExit(f"Missing required tool(s): {', '.join(miss)}. Install FFmpeg first.")
