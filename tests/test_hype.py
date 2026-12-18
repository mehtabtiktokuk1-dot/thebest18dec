import numpy as np
from streamclip.config import build_config
from streamclip import hype


def cfg(**kw):
    args = []
    for k, v in kw.items():
        args += [f"--{k.replace('_', '-')}", str(v)]
    return build_config(args, env={})


class FakeAudio:
    def __init__(self, ex, laugh=None):
        self._ex, self._l = ex, laugh if laugh is not None else np.zeros(len(ex))

    def sec(self, name="excite"):
        return {"excite": self._ex, "laugh": self._l, "speech": np.ones(len(self._ex))}[name]


class FakeChat:
    def __init__(self, score, lag=8.0):
        self.score, self.laugh, self.lag, self.lag_strength = score, np.zeros(len(score)), lag, 0.5


def curve(n, peaks, width=6, base=0.08, seed=0):
    rng = np.random.default_rng(seed)
    x = base + 0.04 * rng.random(n)
    t = np.arange(n)
    for p, h in peaks:
        x = np.maximum(x, base + h * np.exp(-((t - p) / width) ** 2))
    return x


def test_peaks_found_and_ranked():
    n = 900
    ex = curve(n, [(200, 0.9), (500, 0.6), (780, 0.8)])
    sig = hype.build_signals(n, audio=FakeAudio(ex), niche="gaming")
    peaks = hype.find_peaks(sig.fused, 3, 30)
    ts = sorted(int(t) for t, _ in peaks)
    assert all(abs(a - b) <= 4 for a, b in zip(ts, [200, 500, 780])), ts
    assert peaks[0][0] in range(196, 205)


def test_audio_and_chat_agreement_beats_audio_only():
    n = 900
    ex = curve(n, [(200, 0.8), (600, 0.8)])
    chat = curve(n, [(600, 0.9)])
    sig = hype.build_signals(n, audio=FakeAudio(ex), chat=FakeChat(chat), niche="gaming")
    assert sig.fused[600] > sig.fused[200] + 0.1


def test_adaptive_window_follows_the_hype_envelope():
    n = 600
    short = curve(n, [(150, 0.9)], width=3)
    long_ = curve(n, [(400, 0.9)], width=25)
    c = cfg(clip_len=30)
    a0, b0 = hype.clip_window(short, 150, n, c)
    a1, b1 = hype.clip_window(long_, 400, n, c)
    assert (b1 - a1) > (b0 - a0) + 5
    for a, b, p in ((a0, b0, 150), (a1, b1, 400)):
        assert a < p < b
        assert 12 <= b - a <= 90


def test_fixed_length_mode_and_edges():
    n = 300
    c = cfg(clip_len=45, length_mode="fixed")
    a, b = hype.clip_window(curve(n, [(10, 0.9)]), 10, n, c)
    assert a == 0 and abs((b - a) - 45) < 1e-6
    a, b = hype.clip_window(curve(n, [(295, 0.9)]), 295, n, c)
    assert b <= n and b - a >= 40


def test_select_diversity_and_gap():
    mk = lambda i, a, b, f, text="": dict(id=i, start=a, end=b, peak=(a + b) / 2, final=f, text=text)
    cands = [mk(0, 100, 145, .9, "a b c d e f g h i j k l m n"), mk(1, 120, 165, .85, "x y z"),
             mk(2, 400, 445, .8, "a b c d e f g h i j k l m n"), mk(3, 700, 745, .7, "totally different words here for the clip text ok yes"),
             mk(4, 160, 200, .6, "q r s")]
    out = hype.select_moments(cands, 4, min_gap=25)
    ids = [c["id"] for c in out]
    assert 0 in ids and 1 not in ids               # overlaps with the best
    assert 2 not in ids                            # same words as clip 0
    assert 3 in ids


def test_final_score_llm_and_penalties():
    c = cfg()
    base = dict(sig=0.6, audio=7, chat=6.5, laugh=0, heat=0, visual=5, text="hello", text_f=dict(hype=0.3, alert=0, dead_air=0.1))
    a = dict(base)
    hype.final_score(a, c, False)
    b = dict(base, llm_score=0.9, llm=dict(reason="great", complete=True))
    hype.final_score(b, c, True)
    d = dict(base, llm_score=0.2, llm=dict(reason="meh", complete=False))
    hype.final_score(d, c, True)
    e = dict(base, text_f=dict(hype=0.3, alert=1, dead_air=0.1))
    hype.final_score(e, c, False)
    assert b["final"] > a["final"] > d["final"]
    assert e["final"] < a["final"]
    assert all(0 <= x["final"] <= 1 for x in (a, b, d, e))


def test_text_curve_and_merge_mined():
    n = 300
    words = []
    for i in range(300):
        words.append({"w": "OH", "s": 100 + i * 0.1, "e": 100 + i * 0.1 + 0.08})
    words += [{"w": "and", "s": 10 + i, "e": 10.5 + i} for i in range(40)]
    words.sort(key=lambda w: w["s"])
    tc = hype.text_curve(words, n)
    assert tc[110] > tc[30]
    sig = hype.build_signals(n, audio=FakeAudio(curve(n, [(120, 0.8)])), text=tc, niche="irl")
    cands = hype.build_candidates(sig, cfg(), 4, n)
    mined = [dict(start=200.0, end=240.0, score=0.9, hook="h", title="t", tags=["#a"], reason="r")]
    out = hype.merge_mined(list(cands), mined, sig, n)
    assert any(c["source"] == "llm-mine" for c in out)


def test_repetitive_speech_does_not_dedupe_distinct_moments():
    mk = lambda peak, text: dict(start=peak - 6, end=peak + 6, peak=peak, final=0.6, text=text)
    rep = "oh my god " * 12
    assert len(hype.select_moments([mk(20, rep), mk(60, rep)], 2, 20)) == 2           # few distinct words: not a replay
    long_a = " ".join(f"alpha{i}" for i in range(20))
    assert len(hype.select_moments([mk(20, long_a), mk(60, long_a)], 2, 20)) == 1      # a real repeat is still dropped
