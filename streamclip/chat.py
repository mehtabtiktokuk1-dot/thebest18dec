"""Chat as a hype signal: message velocity, emote/hype vocabulary, chants, explicit "clip it" requests - and the
reaction-lag correction.  Viewers type AFTER they see something (Lightor, ICDE'20 measured ~20 s), so a chat spike at
t+lag is attributed back to t; the lag is auto-calibrated by cross-correlating with the audio excitement curve."""
from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .util import log, smooth, squash, warn

DEFAULT_LAG = 8.0

HYPE_TOK = {"pog", "poggers", "pogchamp", "pogu", "w", "huge", "insane", "letsgo", "lets", "gg", "wtf", "omg", "wow",
            "clutch", "crazy", "nuts", "sheesh", "holy", "goat", "cracked", "nolifer", "rip", "ez", "ggs", "ayo",
            "hype", "fire", "lfg", "unreal", "wooo", "woo", "nooo", "noo", "bruh", "damn", "dayum", "yooo", "yoo",
            "monkas", "monkaw", "pepega", "sadge", "copium", "hopium", "clap", "pogs", "omegalul", "kekw", "lul",
            "lulw", "icant", "dead", "cooked", "no way", "nowayyy", "bro"}
LAUGH_TOK = {"kekw", "lul", "lulw", "omegalul", "lmao", "lmfao", "lol", "haha", "hahaha", "xd", "rofl", "kek", "lolll",
             "icant", "dead", "😂", "🤣", "💀"}
CLIP_RE = re.compile(r"(?:^|\s)(?:!clip|clip\s*(?:it|that|this)?|clipped|someone\s+clip)(?:\s|!|$)", re.I)
TOKEN_RE = re.compile(r"[A-Za-z0-9_']+|[\U0001F300-\U0001FAFF☀-➿]")
EMOJI_HYPE = {"🔥", "💀", "😂", "🤣", "😱", "🤯", "👏", "🙌", "❗", "‼"}


@dataclass
class ChatMsg:
    t: float
    user: str
    text: str


# --------------------------------------------------------------------------- collection
def fetch_vod_chat(url, start, end, limit=420):
    """Chat replay for [start, end] of a VOD -> messages with t relative to `start`.
    `url` may also be a local .json file ([{t, user, text}]) - handy offline and in tests."""
    if str(url).lower().endswith(".json") and Path(str(url)).exists():
        try:
            data = json.loads(Path(url).read_text(encoding="utf-8"))
            return [ChatMsg(float(d["t"]) - 0.0, str(d.get("user", "")), str(d.get("text", "")))
                    for d in data if start <= float(d["t"]) <= end or True]
        except Exception as e:
            warn("chat json unreadable:", str(e)[:100])
            return []
    out = []

    def work():
        try:
            from chat_downloader import ChatDownloader
            chat = ChatDownloader().get_chat(url, start_time=int(start), end_time=int(end), message_groups=["messages"])
            for m in chat:
                t = m.get("time_in_seconds")
                if t is None:
                    continue
                a = m.get("author") or {}
                out.append(ChatMsg(float(t) - start, str(a.get("name") or a.get("display_name") or ""),
                                   str(m.get("message") or "")))
        except Exception as e:
            log("chat replay not available:", str(e)[:120])

    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(limit)
    log(f"chat messages collected: {len(out)}")
    return list(out)


class LiveChat:
    """Collects live chat in the background with wall-clock arrival times."""

    def __init__(self):
        self.msgs: list[ChatMsg] = []
        self._lock = threading.Lock()

    def start(self, url):
        def work():
            try:
                from chat_downloader import ChatDownloader
                for m in ChatDownloader().get_chat(url, message_groups=["messages"]):
                    a = m.get("author") or {}
                    with self._lock:
                        self.msgs.append(ChatMsg(time.time(), str(a.get("name") or ""), str(m.get("message") or "")))
            except Exception as e:
                log("live chat not available:", str(e)[:120])
        threading.Thread(target=work, daemon=True).start()

    def between(self, w0, w1):
        with self._lock:
            return [m for m in self.msgs if w0 <= m.t <= w1]

    @property
    def count(self):
        return len(self.msgs)


# --------------------------------------------------------------------------- features
@dataclass
class ChatFeatures:
    n_msgs: int
    rate: np.ndarray
    hype: np.ndarray
    laugh: np.ndarray
    clipreq: np.ndarray
    score: np.ndarray
    lag: float
    lag_strength: float


def _tokens(text):
    return [t.lower() for t in TOKEN_RE.findall(text)]


def estimate_lag(chat_rate, audio_sec, max_lag=25):
    """Lag (s) where chat best follows audio excitement, plus the correlation strength (0..1)."""
    a = np.asarray(audio_sec, dtype=np.float64)
    c = np.asarray(chat_rate, dtype=np.float64)
    n = min(len(a), len(c))
    if n < 60:
        return DEFAULT_LAG, 0.0
    a, c = a[:n], c[:n]
    a = (a - a.mean()) / (a.std() + 1e-9)
    c = (c - c.mean()) / (c.std() + 1e-9)
    best, best_l = -1.0, 0
    for lag in range(0, max_lag + 1):
        r = float((a[: n - lag] * c[lag:]).mean())
        if r > best:
            best, best_l = r, lag
    return float(best_l), float(max(0.0, best))


def _shift_earlier(x, lag):
    lag = int(round(lag))
    if lag <= 0:
        return x
    out = np.zeros_like(x)
    out[: len(x) - lag] = x[lag:]
    return out


def chat_features(msgs, n_seconds, lag=None, audio_sec=None):
    """-> ChatFeatures (None if there are too few messages to mean anything)."""
    msgs = [m for m in (msgs or []) if 0 <= m.t < n_seconds]
    if len(msgs) < 15 or n_seconds <= 0:
        return None
    n = int(n_seconds)
    cnt = np.zeros(n)
    hyp = np.zeros(n)
    lau = np.zeros(n)
    clp = np.zeros(n)
    caps = np.zeros(n)
    users = [set() for _ in range(n)]
    buckets = [[] for _ in range(n)]
    for m in msgs:
        s = min(n - 1, int(m.t))
        toks = _tokens(m.text)
        cnt[s] += 1
        users[s].add(m.user)
        if any(t in HYPE_TOK for t in toks) or any(ch in EMOJI_HYPE for ch in m.text):
            hyp[s] += 1
        if any(t in LAUGH_TOK for t in toks) or any(ch in m.text for ch in ("😂", "🤣", "💀")):
            lau[s] += 1
        if CLIP_RE.search(m.text):
            clp[s] += 1
        letters = [c for c in m.text if c.isalpha()]
        if len(letters) >= 3 and sum(c.isupper() for c in letters) / len(letters) > 0.7:
            caps[s] += 1
        buckets[s].append(re.sub(r"\W+", "", m.text.lower())[:24])

    uniq = np.array([len(u) for u in users], dtype=np.float64)
    rate_raw = smooth(cnt * 0.6 + uniq * 0.4, 5)
    # chant / copypasta: share of the most common message in a rolling 5 s window
    chant = np.zeros(n)
    for s in range(n):
        win = [t for b in buckets[max(0, s - 2): s + 3] for t in b if t]
        if len(win) >= 6:
            chant[s] = Counter(win).most_common(1)[0][1] / len(win)
    div = np.maximum(smooth(cnt, 5), 1e-6)
    hype_share = np.clip(smooth(hyp, 5) / div, 0, 1)
    laugh_share = np.clip(smooth(lau, 5) / div, 0, 1)
    caps_share = np.clip(smooth(caps, 5) / div, 0, 1)
    rate = np.clip(rate_raw / (np.percentile(rate_raw, 98) + 1e-6), 0, 1)
    clip_s = np.clip(smooth(clp, 7) * 2.0, 0, 1)
    boost = 0.6 + 0.4 * np.clip(hype_share + 0.5 * caps_share, 0, 1)
    score = np.clip(rate * boost + 0.25 * clip_s + 0.15 * np.maximum(laugh_share, chant) * rate, 0, 1)

    strength = 0.0
    if lag is None or lag < 0:
        if audio_sec is not None:
            lag, strength = estimate_lag(rate, audio_sec)
            if strength < 0.12:
                lag = DEFAULT_LAG
        else:
            lag = DEFAULT_LAG
    lag = float(lag)
    sh = lambda v: _shift_earlier(v, lag)
    return ChatFeatures(len(msgs), sh(rate), sh(hype_share), sh(laugh_share), sh(clip_s), sh(score), lag, strength)
