"""Audio excitement analysis.

Per 0.5 s block we extract loudness, onset strength, spectral brightness, voiced pitch and modulation features, then
fuse them into a single `excite` curve.  The fusion deliberately uses BOTH a weighted mean (smooth ranking) and a
noisy-OR (agreement between independent cues raises confidence), so a scream, a laugh burst or a crowd roar each
stand out on their own while mixed cues stand out even more.

Everything is vectorised numpy (no scipy).  Long VODs are streamed through ffmpeg in chunks so memory stays bounded.
"""
from __future__ import annotations

import subprocess
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .util import SR, log, noisy_or, robust_z, smooth, squash, warn

HOP = 0.5                               # seconds per feature block
BLK = int(SR * HOP)                     # samples per block
FRAME, FHOP, NFFT = 400, 160, 512       # STFT: 25 ms window, 10 ms hop (50 frames per block)
FPB = BLK // FHOP
_WIN = np.hanning(FRAME + 1)[:-1].astype(np.float32)             # periodic Hann
_FREQ = np.fft.rfftfreq(NFFT, 1.0 / SR)
_VOICE = (_FREQ >= 300) & (_FREQ <= 3400)
_HF = _FREQ >= 2500

FEATURES = ["db", "burst", "loud", "flux", "hf", "voice", "pitch_hz", "pitch_up", "laugh", "scream", "event",
            "speech", "excite"]


@dataclass
class AudioFeatures:
    hop: float = HOP
    n: int = 0
    db: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    burst: np.ndarray = None
    loud: np.ndarray = None
    flux: np.ndarray = None
    hf: np.ndarray = None
    voice: np.ndarray = None
    pitch_hz: np.ndarray = None
    pitch_up: np.ndarray = None
    laugh: np.ndarray = None
    scream: np.ndarray = None
    event: np.ndarray = None
    speech: np.ndarray = None
    excite: np.ndarray = None
    silent: np.ndarray = None

    def __post_init__(self):
        for k in FEATURES + ["silent"]:
            if getattr(self, k) is None:
                setattr(self, k, np.zeros(self.n, bool if k == "silent" else np.float32))

    def times(self):
        """Block centre times (s)."""
        return (np.arange(self.n) + 0.5) * self.hop

    def sec(self, name="excite"):
        """Per-second curve (max-pooled over the blocks of each second)."""
        v = getattr(self, name)
        m = int(self.n * self.hop)
        if m <= 0:
            return np.zeros(0, np.float32)
        k = max(1, int(round(1 / self.hop)))
        return np.asarray(v[: m * k], dtype=np.float32).reshape(m, k).max(1)

    def at(self, name, t):
        i = int(np.clip(t / self.hop, 0, max(0, self.n - 1)))
        return float(getattr(self, name)[i]) if self.n else 0.0

    def slice(self, t0, t1):
        a, b = max(0, int(t0 / self.hop)), min(self.n, int(np.ceil(t1 / self.hop)))
        out = AudioFeatures(hop=self.hop, n=max(0, b - a))
        for k in FEATURES + ["silent"]:
            setattr(out, k, getattr(self, k)[a:b].copy())
        return out

    def summary(self, t0, t1):
        s = self.slice(t0, t1)
        if s.n == 0:
            return {"excite_mean": 0.0, "excite_max": 0.0, "laugh": 0.0, "scream": 0.0, "event": 0.0, "speech": 0.0}
        return {"excite_mean": float(s.excite.mean()), "excite_max": float(s.excite.max()),
                "laugh": float(s.laugh.max()), "scream": float(s.scream.max()), "event": float(s.event.max()),
                "speech": float(s.speech.mean())}


# --------------------------------------------------------------------------- decoding
def decode_audio(source, ss=None, dur=None, sr=SR):
    """-> int16 mono at `sr`. `source`: Source (absolute times) or path/URL string."""
    cmd = _ffmpeg_audio_cmd(source, ss, dur, sr)
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 and not r.stdout:
        raise RuntimeError("audio decode failed: " + r.stderr.decode("utf-8", "ignore")[-300:])
    return np.frombuffer(r.stdout[: len(r.stdout) // 2 * 2], dtype=np.int16)


def _ffmpeg_audio_cmd(source, ss, dur, sr):
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if hasattr(source, "a_args"):
        cmd += source.a_args(ss or 0.0)
    else:
        if ss:
            cmd += ["-ss", f"{ss:.3f}"]
        if str(source).startswith("http") and ".m3u8" not in str(source):
            cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
        cmd += ["-i", str(source)]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    return cmd + ["-vn", "-sn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1"]


# --------------------------------------------------------------------------- per-chunk raw features
class _Raw:
    """Accumulates raw per-block features over chunks."""

    def __init__(self):
        self.db, self.flux, self.hf, self.voice, self.f0, self.voiced, self.event, self.env = [], [], [], [], [], [], [], []

    def add(self, **kw):
        for k, v in kw.items():
            getattr(self, k).append(v)

    def cat(self, k):
        v = getattr(self, k)
        return np.concatenate(v) if v else np.zeros(0)


def _frames(x, size, hop):
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(x, size)[::hop]


def _process_chunk(x, raw: _Raw, events=None):
    """x: float32 mono, length multiple of BLK."""
    nb = len(x) // BLK
    if nb == 0:
        return
    blocks = x[: nb * BLK].reshape(nb, BLK)
    raw.add(db=10 * np.log10((blocks.astype(np.float64) ** 2).mean(1) + 1e-12))

    pad = np.concatenate([x[: nb * BLK], np.zeros(NFFT, np.float32)])
    fr = _frames(pad, FRAME, FHOP)[: nb * FPB]
    spec = np.abs(np.fft.rfft(fr * _WIN, NFFT, axis=1)).astype(np.float32)             # (nb*50, 257)
    p = spec ** 2
    tot = p.sum(1) + 1e-9
    ev, eh = p[:, _VOICE].sum(1), p[:, _HF].sum(1)
    lg = np.log1p(spec * 30.0)
    d = np.diff(lg, axis=0, prepend=lg[:1])
    flux_f = np.maximum(d, 0).sum(1)
    raw.add(flux=flux_f.reshape(nb, FPB).mean(1),
            hf=(eh / tot).reshape(nb, FPB).mean(1),
            voice=(ev / tot).reshape(nb, FPB).mean(1),
            env=np.sqrt(ev + 1e-9).astype(np.float32))                                 # 100 Hz voice envelope

    # pitch: 40 ms frames every 100 ms (5 per block)
    pf = _frames(np.concatenate([x[: nb * BLK], np.zeros(640, np.float32)]), 640, 1600)[: nb * 5]
    pf = (pf - pf.mean(1, keepdims=True)) * np.hanning(640).astype(np.float32)
    ac = np.fft.irfft(np.abs(np.fft.rfft(pf, 2048, axis=1)) ** 2, axis=1)[:, :260]
    r0 = ac[:, 0] + 1e-9
    lo, hi = SR // 500, SR // 70
    seg = ac[:, lo:hi]
    lag = seg.argmax(1) + lo
    peak = seg.max(1) / r0
    energy_ok = r0 > 1e-4 * 640
    voiced = (peak > 0.45) & energy_ok
    f0 = np.where(voiced, SR / lag, np.nan)
    f0b = f0.reshape(nb, 5)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(f0b, axis=1)
    raw.add(f0=med, voiced=voiced.reshape(nb, 5).mean(1))

    if events is not None:
        try:
            raw.add(event=events.block_scores(x[: nb * BLK], nb))
        except Exception as e:
            warn("audio-event model failed, disabling:", str(e)[:120])
            raw.event = []
            events = None
    return events


def _rolling_median(v, w, step=1):
    """Centred rolling median. Windows are truncated (not edge-padded) at the ends of the signal, so one odd value in
    the very first block cannot drag the baseline of the whole first half-window (padding repeats it w/2 times)."""
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return v
    half = w // 2
    idx = np.arange(0, v.size, step)
    out = np.array([np.median(v[max(0, i - half): i + w - half]) for i in idx])
    return out if step == 1 else np.interp(np.arange(v.size), idx, out)


def _rolling_nanmedian(v, w, step=20):
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return v
    half = w // 2
    idx = np.arange(0, v.size, step)
    out = []
    with np.errstate(all="ignore"):
        for i in idx:
            seg = v[max(0, i - half): i + w - half]
            seg = seg[~np.isnan(seg)]
            out.append(np.median(seg) if seg.size >= 5 else np.nan)
    out = np.array(out)
    if np.all(np.isnan(out)):
        return np.full(v.size, np.nan)
    good = ~np.isnan(out)
    return np.interp(np.arange(v.size), idx[good], out[good])


def _laughter(env, n_blocks):
    """Laughter-likeness per block from the 100 Hz voice envelope: periodic 3-8 Hz bursts."""
    if len(env) < 250 or n_blocks == 0:
        return np.zeros(n_blocks, np.float32)
    e = np.log1p(env.astype(np.float64) * 20)
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.pad(e, (100, 300), mode="edge")
    wins = sliding_window_view(pad, 200)[::50][:n_blocks]                           # 2 s windows, one per block
    w = wins - wins.mean(1, keepdims=True)
    den = (w ** 2).sum(1) + 1e-9
    best = np.zeros(len(w))
    for l in range(12, 31):
        best = np.maximum(best, (w[:, :-l] * w[:, l:]).sum(1) / den)
    depth = wins.std(1) / (wins.mean(1) + 1e-9)
    gate = np.clip((depth - 0.04) / 0.08, 0, 1)
    out = np.clip((best - 0.40) / 0.40, 0, 1) * gate
    if len(out) < n_blocks:
        out = np.pad(out, (0, n_blocks - len(out)))
    return out.astype(np.float32)


def _finalize(raw: _Raw) -> AudioFeatures:
    db = raw.cat("db").astype(np.float64)
    n = len(db)
    if n == 0:
        return AudioFeatures(n=0)
    flux, hf, voice = raw.cat("flux"), raw.cat("hf"), raw.cat("voice")
    f0, voiced = raw.cat("f0"), raw.cat("voiced")
    event = raw.cat("event")
    if len(event) != n:                                  # model missing, or it died part-way
        event = np.zeros(n)
    env = raw.cat("env")

    silent = db < -55
    med = _rolling_median(db, 121, step=max(1, n // 4000))
    burst = np.clip((db - med) / 14.0, 0, 1)
    loud = squash(np.maximum(robust_z(db), 0) / 3.0)
    flux_n = squash(np.maximum(robust_z(flux), 0) / 3.0)
    hf_n = squash(np.maximum(robust_z(hf), 0) / 3.0)

    base = _rolling_nanmedian(f0, 600)
    with np.errstate(all="ignore"):
        up = (f0 - base) / base / 0.40
    pitch_up = np.where(np.isnan(up), 0.0, np.clip(up, 0, 1))
    laugh = _laughter(env, n) * np.clip(0.4 + 0.6 * np.maximum(loud, burst), 0, 1)
    f0f = np.nan_to_num(f0, nan=0.0)
    scream = np.clip((f0f - 350) / 250, 0, 1) * np.maximum(loud, burst) * (0.5 + 0.5 * hf_n)
    speech = np.clip(voice * 1.4, 0, 1) * voiced * (~silent)

    base_mix = (0.34 * burst + 0.20 * loud + 0.14 * flux_n + 0.12 * hf_n + 0.10 * pitch_up
                + 0.10 * np.maximum(laugh, scream))
    nor = noisy_or([burst, loud, flux_n, pitch_up, np.maximum(laugh, scream), event],
                   [.6, .5, .4, .35, .5, .7])
    ex = 0.55 * base_mix + 0.45 * nor
    ex = smooth(ex, 3)
    ex[silent] = 0.0
    ex = np.clip(ex, 0, 1)
    f = lambda a: np.asarray(a, dtype=np.float32)
    return AudioFeatures(n=n, db=f(db), burst=f(burst), loud=f(loud), flux=f(flux_n), hf=f(hf_n), voice=f(voice),
                         pitch_hz=f(f0f), pitch_up=f(pitch_up), laugh=f(laugh), scream=f(scream), event=f(event),
                         speech=f(speech), excite=f(ex), silent=silent)


# --------------------------------------------------------------------------- public API
def analyze_audio(samples, use_events=False, models_dir=None) -> AudioFeatures:
    """samples: int16 or float32 mono @16 kHz."""
    x = np.asarray(samples)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    x = x.astype(np.float32)
    nb = len(x) // BLK
    raw = _Raw()
    if nb == 0:
        return AudioFeatures(n=0)
    ev = EventModel.load(models_dir) if use_events else None
    _process_chunk(x[: nb * BLK], raw, ev)
    return _finalize(raw)


def analyze_audio_stream(source, ss=None, dur=None, use_events=False, models_dir=None, chunk_s=120) -> AudioFeatures:
    """Stream audio through ffmpeg in chunks (bounded memory), then normalise globally."""
    cmd = _ffmpeg_audio_cmd(source, ss, dur, SR)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    raw = _Raw()
    ev = EventModel.load(models_dir) if use_events else None
    chunk_bytes = int(chunk_s * SR) * 2
    carry = np.zeros(0, np.float32)
    try:
        while True:
            buf = bytearray()
            while len(buf) < chunk_bytes:
                part = proc.stdout.read(chunk_bytes - len(buf))
                if not part:
                    break
                buf += part
            if not buf:
                break
            x = np.frombuffer(bytes(buf[: len(buf) // 2 * 2]), np.int16).astype(np.float32) / 32768.0
            x = np.concatenate([carry, x])
            nb = len(x) // BLK
            if nb:
                ev = _process_chunk(x[: nb * BLK], raw, ev)
            carry = x[nb * BLK:]
            if len(buf) < chunk_bytes:
                break
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        proc.kill()
        proc.wait()
    return _finalize(raw)


# --------------------------------------------------------------------------- optional audio-event model (YAMNet)
_YAMNET_MODEL_URLS = [("https://huggingface.co/audiojs/yamnet/resolve/main/yamnet.fp16.onnx", "yamnet.fp16.onnx"),
                      ("https://huggingface.co/audiomagic/yamnet-onnx/resolve/main/yamnet.onnx", "yamnet.onnx")]
_YAMNET_MAP_URLS = ["https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv",
                    "https://huggingface.co/audiomagic/yamnet-onnx/resolve/main/yamnet_class_map.csv"]
_EVENT_GROUPS = {
    "laugh": (0.9, ["Laughter", "Giggle", "Belly laugh", "Chuckle, chortle", "Snicker"]),
    "scream": (1.0, ["Screaming", "Shout", "Yell", "Whoop", "Bellow", "Battle cry"]),
    "crowd": (0.8, ["Cheering", "Applause", "Crowd", "Hubbub, speech noise, speech babble"]),
    "impact": (0.6, ["Gunshot, gunfire", "Explosion", "Boom", "Machine gun", "Burst, pop"]),
}
_event_state = {"tried": False, "model": None}


def _mel_matrix(n_mel=64, bins=257, sr=16000, lo=125.0, hi=7500.0):
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    lin = np.linspace(0, sr / 2, bins)[1:]
    edges = np.linspace(mel(lo), mel(hi), n_mel + 2)
    lower, center, upper = edges[:-2], edges[1:-1], edges[2:]
    m = mel(lin)[:, None]
    w = np.maximum(0.0, np.minimum((m - lower) / (center - lower), (upper - m) / (upper - center)))
    return np.pad(w, ((1, 0), (0, 0))).astype(np.float32)


def yamnet_patches(x):
    """float32 mono 16 kHz -> (n, 96, 64) log-mel patches (0.96 s every 0.48 s)."""
    x = np.asarray(x, np.float32)
    if len(x) < 15600:
        x = np.pad(x, (0, 15600 - len(x)))
    fr = _frames(x, 400, 160)
    win = np.hanning(401)[:-1].astype(np.float32)
    mag = np.abs(np.fft.rfft(fr * win, 512, axis=1)).astype(np.float32)
    logmel = np.log(mag @ _mel_matrix() + 0.001)
    if len(logmel) < 96:
        logmel = np.pad(logmel, ((0, 96 - len(logmel)), (0, 0)), mode="edge")
    return np.stack([logmel[i:i + 96] for i in range(0, len(logmel) - 95, 48)])


class EventModel:
    """YAMNet via onnxruntime. Fail-soft: `load()` returns None if anything about the model is unavailable."""

    def __init__(self, sess, groups):
        self.sess, self.groups = sess, groups
        i = sess.get_inputs()[0]
        self.mode = "patches" if i.name == "patches" or (len(i.shape) == 3) else "waveform"
        self.in_name = i.name

    @classmethod
    def load(cls, models_dir=None):
        if _event_state["tried"]:
            return _event_state["model"]
        _event_state["tried"] = True
        try:
            import onnxruntime as ort
            d = Path(models_dir or "models")
            d.mkdir(parents=True, exist_ok=True)
            mp = _fetch(d, _YAMNET_MODEL_URLS)
            cm = _fetch(d, [(u, "yamnet_class_map.csv") for u in _YAMNET_MAP_URLS])
            names = {}
            for ln in Path(cm).read_text(encoding="utf-8").splitlines()[1:]:
                parts = ln.split(",", 2)
                if len(parts) == 3:
                    names[parts[2].strip().strip('"')] = int(parts[0])
            groups = {g: (w, [names[n] for n in ns if n in names]) for g, (w, ns) in _EVENT_GROUPS.items()}
            groups = {g: v for g, v in groups.items() if v[1]}
            if not groups:
                raise RuntimeError("class map did not contain the expected labels")
            so = ort.SessionOptions()
            so.log_severity_level = 3
            _event_state["model"] = cls(ort.InferenceSession(str(mp), so, providers=["CPUExecutionProvider"]), groups)
            log("audio-event model loaded (laughter / scream / crowd / impact detection)")
        except Exception as e:
            log("audio-event model unavailable (continuing without it):", str(e)[:140])
        return _event_state["model"]

    def block_scores(self, x, nb):
        if self.mode == "patches":
            out = self.sess.run(None, {self.in_name: yamnet_patches(x)})[0]
        else:
            out = self.sess.run(None, {self.in_name: x.astype(np.float32)})[0]
        out = np.asarray(out)
        if out.ndim != 2 or out.shape[1] != 521:
            raise RuntimeError(f"unexpected model output {out.shape}")
        ev = np.zeros(len(out))
        for w, idx in self.groups.values():
            ev = np.maximum(ev, w * out[:, idx].max(1))
        centers = 0.48 * np.arange(len(ev)) + 0.48                            # patch centre times
        return np.interp((np.arange(nb) + 0.5) * HOP, centers, ev).astype(np.float32)


def _fetch(d: Path, candidates):
    import requests
    for url, name in candidates:
        f = d / name
        if f.exists() and f.stat().st_size > 1000:
            return f
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200 and len(r.content) > 1000:
                f.write_bytes(r.content)
                return f
        except Exception:
            continue
    raise RuntimeError("download failed: " + candidates[0][1])
