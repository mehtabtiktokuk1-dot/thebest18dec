import numpy as np
from streamclip.chat import ChatMsg, chat_features, estimate_lag, CLIP_RE


def synth(n=600, bursts=(100, 250, 400), lag=12, seed=0):
    rng = np.random.default_rng(seed)
    audio = np.zeros(n)
    msgs = []
    for t in range(n):
        for _ in range(rng.poisson(0.4)):
            msgs.append(ChatMsg(t + rng.random(), f"u{rng.integers(50)}", "hello there"))
    for b in bursts:
        audio[b: b + 4] = 1.0
        for k in range(60):
            msgs.append(ChatMsg(b + lag + rng.random() * 4, f"v{k % 25}", "KEKW POG" if k % 2 else "LUL"))
    return audio, msgs


def test_lag_estimation_and_shift():
    audio, msgs = synth(lag=12)
    cf0 = chat_features(msgs, 600, lag=0)
    lag, strength = estimate_lag(cf0.rate, audio)
    assert abs(lag - 12) <= 2 and strength > 0.3
    cf = chat_features(msgs, 600, audio_sec=audio)
    assert abs(cf.lag - 12) <= 2
    assert abs(int(np.argmax(cf.score[60:150])) + 60 - 102) <= 5          # shifted back onto the audio burst


def test_too_few_messages_returns_none():
    assert chat_features([ChatMsg(1, "a", "hi")] * 5, 100) is None


def test_clip_requests_and_laughs_detected():
    msgs = [ChatMsg(50 + i * 0.1, f"u{i}", "CLIP IT") for i in range(20)] + \
           [ChatMsg(10 + i, "x", "hello") for i in range(30)]
    cf = chat_features(msgs, 120, lag=0)
    assert cf.clipreq[50:55].max() > 0.5 and cf.score[52] > cf.score[10]
    assert CLIP_RE.search("!clip") and CLIP_RE.search("someone clip that") and not CLIP_RE.search("a paperclip")


def test_chant_boosts_score():
    chant = [ChatMsg(30 + i * 0.2, f"u{i}", "LETS GO") for i in range(40)]
    noise = [ChatMsg(5 + i * 0.5, f"n{i}", f"random words {i}") for i in range(40)]
    cf = chat_features(chant + noise, 100, lag=0)
    assert cf.score[32] > cf.score[10]
