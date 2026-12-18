"""Audio-side editing in numpy at 48 kHz stereo float32 (shape (n, 2)): loading, jump-cut joins with crossfades,
synthesised sound effects, profanity bleeps, music beds with voice ducking."""
from __future__ import annotations

import os
import random
import subprocess
import wave
from pathlib import Path

import numpy as np

SR_OUT = 48000
MUSIC_EXT = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus")


# --------------------------------------------------------------------------- io
def load_audio(source, t0=None, dur=None, sr=SR_OUT):
    """Decode audio to (n, 2) float32. `source` = Source object (absolute times) or a file path / URL string."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if hasattr(source, "a_args"):
        cmd += source.a_args(t0 if t0 is not None else 0.0)
    else:
        if t0:
            cmd += ["-ss", f"{t0:.3f}"]
        if str(source).startswith("http") and ".m3u8" not in str(source):
            cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
        cmd += ["-i", str(source)]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-vn", "-sn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError("audio decode failed: " + r.stderr.decode("utf-8", "ignore")[-300:])
    a = np.frombuffer(r.stdout, dtype=np.float32)
    a = a[: len(a) // 2 * 2].reshape(-1, 2)
    return a.copy()


def write_wav(path, audio, sr=SR_OUT):
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        a = np.stack([a, a], 1)
    pcm = (np.clip(a, -1, 1) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _stereo(a):
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        a = np.stack([a, a], 1)
    return a


# --------------------------------------------------------------------------- jump cuts
def apply_keep_ranges(audio, ranges, sr=SR_OUT, xfade_ms=12):
    """Concatenate kept ranges with short equal-power crossfades. -> (audio, mapping[(src0, src1, dst0)])."""
    audio = _stereo(audio)
    n = len(audio)
    xf = int(sr * xfade_ms / 1000)
    pieces, mapping, dst = [], [], 0
    for t0, t1 in ranges:
        a0, a1 = int(max(0, t0) * sr), int(min(n, t1 * sr))
        if a1 - a0 < 8:
            continue
        seg = audio[a0:a1].copy()
        if pieces and xf > 0 and len(seg) > 2 * xf and len(pieces[-1]) > 2 * xf:
            ramp = np.linspace(0, np.pi / 2, xf, dtype=np.float32)
            prev = pieces[-1]
            prev[-xf:] = prev[-xf:] * np.cos(ramp)[:, None] + seg[:xf] * np.sin(ramp)[:, None]
            seg = seg[xf:]
            a0 += xf
            dst -= xf
        mapping.append((a0 / sr, a1 / sr, dst / sr))
        pieces.append(seg)
        dst += len(seg)
    out = np.concatenate(pieces, 0) if pieces else np.zeros((0, 2), np.float32)
    return out, mapping


def remap_time(t, mapping):
    for s0, s1, d0 in mapping:
        if s0 <= t <= s1:
            return d0 + (t - s0)
    return None


def remap_range(t0, t1, mapping):
    """Source range -> list of destination ranges (clipped to kept parts)."""
    out = []
    for s0, s1, d0 in mapping:
        a, b = max(t0, s0), min(t1, s1)
        if b > a:
            out.append((d0 + (a - s0), d0 + (b - s0)))
    return out


# --------------------------------------------------------------------------- synthesised SFX
def _fade(x, n):
    n = min(n, len(x) // 2)
    if n > 0:
        r = np.linspace(0, 1, n, dtype=np.float32)
        x[:n] *= r
        x[-n:] *= r[::-1]
    return x


def _norm(x, peak=0.9):
    m = float(np.max(np.abs(x))) or 1.0
    return (x / m * peak).astype(np.float32)


def synth_sfx(kind, sr=SR_OUT, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "whoosh":
        n = int(0.42 * sr)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n)
        # band-pass sweep: low -> high, done by mixing smoothed versions of the noise
        k = np.linspace(80, 6, n)                                         # moving-average length (long = low band)
        cs = np.cumsum(np.insert(noise, 0, 0))
        idx = np.arange(n)
        lo = np.maximum(idx - k.astype(int), 0)
        smooth = (cs[idx + 1] - cs[lo]) / (k.astype(int) + 1)
        band = noise - smooth * 0.2
        env = np.sin(np.pi * (t / t[-1])) ** 1.6
        return _fade(_norm(band * env), int(0.01 * sr))
    if kind == "hit":
        n = int(0.55 * sr)
        t = np.arange(n) / sr
        f = 38 + 17 * np.exp(-t * 18)
        thump = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 7)
        click = rng.standard_normal(n) * np.exp(-t * 90) * 0.5
        tail = rng.standard_normal(n) * np.exp(-t * 9) * 0.05
        return _fade(_norm(thump + click + tail), int(0.004 * sr))
    if kind == "pop":
        n = int(0.12 * sr)
        t = np.arange(n) / sr
        f = 520 - 2600 * t
        x = np.sin(2 * np.pi * np.cumsum(np.maximum(f, 120)) / sr) * np.exp(-t * 38)
        return _fade(_norm(x, 0.8), int(0.002 * sr))
    if kind == "riser":
        n = int(1.2 * sr)
        t = np.arange(n) / sr
        f = 180 + 900 * (t / t[-1]) ** 2
        tone = np.sin(2 * np.pi * np.cumsum(f) / sr) * 0.5
        noise = rng.standard_normal(n) * 0.35 * (t / t[-1])
        return _fade(_norm((tone + noise) * (t / t[-1]) ** 1.2), int(0.02 * sr))
    if kind == "ding":
        n = int(0.35 * sr)
        t = np.arange(n) / sr
        x = (np.sin(2 * np.pi * 1318 * t) + 0.5 * np.sin(2 * np.pi * 2637 * t)) * np.exp(-t * 11)
        return _fade(_norm(x, 0.8), int(0.002 * sr))
    raise ValueError(f"unknown sfx kind: {kind}")


def soft_limit(audio, ceiling=0.97):
    a = np.asarray(audio, dtype=np.float32)
    knee = 0.8
    mag = np.abs(a)
    over = mag > knee
    if over.any():
        a = a.copy()
        m = mag[over]
        a[over] = np.sign(a[over]) * (knee + (ceiling - knee) * np.tanh((m - knee) / (ceiling - knee)))
    return a


def mix_sfx(audio, events, sr=SR_OUT):
    """events: (t, kind, gain_db) tuples or dicts {"t","kind","gain_db","end_at"} -> mixed copy."""
    out = _stereo(audio).copy()
    for i, ev in enumerate(events or []):
        if isinstance(ev, dict):
            t, kind, g, end_at = ev["t"], ev["kind"], ev.get("gain_db", -18.0), ev.get("end_at", False)
        else:
            t, kind, g = ev[0], ev[1], (ev[2] if len(ev) > 2 else -18.0)
            end_at = False
        try:
            s = synth_sfx(kind, sr, seed=i) * (10 ** (g / 20))
        except ValueError:
            continue
        start = int((t - (len(s) / sr if end_at else 0)) * sr)
        a0, a1 = max(0, start), min(len(out), start + len(s))
        if a1 > a0:
            seg = s[a0 - start: a1 - start]
            out[a0:a1] += seg[:, None]
    return soft_limit(out)


# --------------------------------------------------------------------------- bleeps
def bleep(audio, ranges, mode="beep", sr=SR_OUT):
    out = _stereo(audio).copy()
    n = len(out)
    for t0, t1 in ranges or []:
        a0, a1 = int(max(0, t0 - 0.03) * sr), int(min(n, (t1 + 0.03) * sr))
        if a1 - a0 < 16:
            continue
        out[a0:a1] = 0
        if mode == "beep":
            t = np.arange(a1 - a0) / sr
            tone = (np.sin(2 * np.pi * 1000 * t) * 10 ** (-14 / 20)).astype(np.float32)
            tone = _fade(tone, int(0.008 * sr))
            out[a0:a1] += tone[:, None]
    return out


# --------------------------------------------------------------------------- envelopes, filters
def voice_envelope(audio, sr=SR_OUT, win_ms=40):
    a = _stereo(audio).mean(1)
    w = max(1, int(sr * win_ms / 1000))
    m = len(a) // w
    if m == 0:
        return np.zeros(0, np.float32)
    return np.sqrt((a[: m * w].reshape(m, w) ** 2).mean(1)).astype(np.float32)


# --------------------------------------------------------------------------- music
def list_music(path):
    if not path:
        return []
    p = Path(path)
    if p.is_file():
        return [str(p)]
    if p.is_dir():
        return sorted(str(f) for f in p.rglob("*") if f.suffix.lower() in MUSIC_EXT)
    return []


def pick_music(path, seed=0):
    files = list_music(path)
    return random.Random(seed).choice(files) if files else None


def _loop_to(m, n, sr, xf_s=1.0):
    if len(m) >= n:
        return m[:n]
    xf = int(xf_s * sr)
    out = m.copy()
    while len(out) < n:
        if len(m) > 2 * xf and len(out) > 2 * xf:
            ramp = np.linspace(0, np.pi / 2, xf, dtype=np.float32)
            out[-xf:] = out[-xf:] * np.cos(ramp)[:, None] + m[:xf] * np.sin(ramp)[:, None]
            out = np.concatenate([out, m[xf:]], 0)
        else:
            out = np.concatenate([out, m], 0)
    return out[:n]


def mix_music(audio, music_path, level_db=-24.0, duck_db=-12.0, sr=SR_OUT, seed=0):
    """Mix a music bed under `audio`, ducked while the voice envelope is high. No loudness normalisation here."""
    audio = _stereo(audio)
    n = len(audio)
    if n == 0 or not music_path:
        return audio
    f = pick_music(music_path, seed)
    if not f:
        return audio
    try:
        m = load_audio(f, sr=sr)
    except Exception:
        return audio
    if len(m) < sr:
        return audio
    start = random.Random(seed).randint(0, max(0, len(m) - n)) if len(m) > n else 0
    m = _loop_to(m[start:], n, sr)
    # normalise the bed to a consistent RMS then apply level_db
    rms = float(np.sqrt((m ** 2).mean())) or 1e-4
    m = m / rms * 0.1 * 10 ** (level_db / 20 + 1.0)                      # 0.1 = -20 dBFS reference
    # fades
    f_n = min(int(0.6 * sr), n // 4)
    if f_n > 0:
        ramp = np.linspace(0, 1, f_n, dtype=np.float32)
        m[:f_n] *= ramp[:, None]
        m[-f_n:] *= ramp[::-1][:, None]
    # ducking gain from the voice envelope (attack ~50 ms, release ~400 ms)
    hop = int(sr * 0.04)
    env = voice_envelope(audio, sr, 40)
    thr = max(0.01, float(np.percentile(env, 60)) * 0.8) if len(env) else 0.01
    target = np.where(env > thr, 10 ** (duck_db / 20), 1.0).astype(np.float32)
    g = np.empty_like(target)
    cur = 1.0
    a_att, a_rel = 1 - np.exp(-0.04 / 0.05), 1 - np.exp(-0.04 / 0.4)
    for i, tg in enumerate(target):
        cur += (tg - cur) * (a_att if tg < cur else a_rel)
        g[i] = cur
    gain = np.repeat(g, hop)[:n]
    if len(gain) < n:
        gain = np.pad(gain, (0, n - len(gain)), mode="edge")
    return soft_limit(audio + m * gain[:, None])
