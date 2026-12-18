import types
import numpy as np
from streamclip import speech as S


def W(text, t=0.0, dt=0.4, gap_after=None):
    out = []
    for i, w in enumerate(text.split()):
        out.append({"w": w, "s": t, "e": t + dt * 0.8})
        t += dt + ((gap_after or {}).get(i, 0))
    return out


def test_profanity_mask_and_bleep():
    ws = W("this is fucking insane, holy shit!")
    out, r = S.apply_profanity(ws, "mask")
    assert out[2]["w"].startswith("f**") and out[2]["prof"] and r == []
    out, r = S.apply_profanity(ws, "bleep")
    assert len(r) == 2
    assert S.apply_profanity(ws, "keep")[0][2]["w"] == "fucking"
    assert not S.is_profane("class") and not S.is_profane("assistant") and S.is_profane("Fuck!")
    assert S.mask_word("Shit!") == "S***!"


def test_text_features_alerts_and_hype():
    hot = W("NO WAY!! oh my god did you see that!! that was insane!")
    f = S.text_features(hot, 0, 5)
    assert f["keyword"] > 0.5 and f["exclaim"] >= 3 and f["hype"] > 0.3
    boring = W("thank you so much for the sub welcome to the stream everyone")
    fb = S.text_features(boring, 0, 5)
    assert fb["alert"] == 1.0 and fb["hype"] < f["hype"] * 0.6


def test_snap_to_pauses_prefers_sentence_edges():
    ws = W("so we were walking down the street. and then he screamed really loud. everyone froze. it was crazy.",
           gap_after={5: 0.6, 10: 0.6, 12: 0.6})
    t0 = ws[7]["s"] + 0.1                      # mid-sentence
    t1 = ws[11]["e"] - 0.3
    s, e = S.snap_to_pauses(ws, t0, t1, tol=3.0)
    starts = [w["s"] for w in ws]
    assert s <= t0 and any(abs(s - (x - 0.25)) < 0.3 or abs(s - x) < 0.3 for x in starts)
    assert e >= t1 - 0.01
    assert S.snap_to_pauses(ws[:2], 0, 1) == (0, 1)                  # too few words: unchanged


def test_emphasis_numbers_and_shout():
    ws = W("he did 300 damage in ONE shot never again")
    em = S.mark_emphasis(ws, extra=["shot"], max_frac=0.4)
    assert sum(w["emph"] for w in S.mark_emphasis(ws, extra=["shot"])) == 1      # default cap is 20%
    flagged = {w["w"] for w in em if w["emph"]}
    assert "300" in flagged and "ONE" in flagged and "shot" in flagged


def test_hooks_and_title():
    h = S.fallback_hook("It was quiet. Then he did the impossible in the final second!", "gaming")
    assert 1 <= len(h.split()) <= 8
    assert S.fallback_hook("", "podcast", 1) in S.HOOK_POOL["podcast"]
    assert len(S.fallback_title("x " * 100)) <= 70


def test_drop_repeats():
    ws = W("the " * 12 + "end")
    assert len(S._drop_repeats(ws)) < 6


def test_transcriber_with_fake_model(monkeypatch):
    seg = lambda s, e, t, ws: types.SimpleNamespace(start=s, end=e, text=t, no_speech_prob=0.0, avg_logprob=-0.3,
                                                    compression_ratio=1.2, words=ws)
    word = lambda w, s, e: types.SimpleNamespace(word=w, start=s, end=e, probability=0.9)
    class FakeModel:
        def transcribe(self, x, **kw):
            assert kw["word_timestamps"] and kw["vad_filter"]
            segs = [seg(0.5, 1.5, " hello world", [word(" hello", 0.5, 0.9), word(" world", 1.0, 1.4)]),
                    types.SimpleNamespace(start=2, end=3, text=" junk", no_speech_prob=0.9, avg_logprob=-2.0,
                                          compression_ratio=1.0, words=[])]
            return iter(segs), types.SimpleNamespace(language="en")
    tr = S.Transcriber("base")
    tr._model = FakeModel()
    out = tr.transcribe(np.zeros(16000 * 5, np.float32), offset=100.0)
    assert [w["w"] for w in out.words] == ["hello", "world"] and abs(out.words[0]["s"] - 100.5) < 1e-6
    assert out.language == "en" and out.text == "hello world"
    long = tr.transcribe_chunks(np.zeros(16000 * 25, np.float32), chunk_s=10, overlap_s=2, log_every=False)
    assert len(long.words) >= 2


def test_transcriber_fails_soft_once(monkeypatch, capsys):
    import sys, types
    from streamclip import speech as S
    calls = {"n": 0}

    class Boom:
        def __init__(self, *a, **k):
            calls["n"] += 1
            raise OSError("403 Forbidden")

    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = Boom
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    tr = S.Transcriber("base")
    x = np.zeros(16000 * 3, np.float32)
    for _ in range(4):
        t = tr.transcribe(x, offset=10.0)
        assert not t.words and not t.segments
    assert calls["n"] == 1 and tr.failed and not tr.available



def test_cohere_word_timestamps_and_offset(monkeypatch):
    import requests
    monkeypatch.setenv("COHERE_API_KEY", "test-token")
    seen = {}

    class Response:
        ok = True
        status_code = 200
        text = ""

        def json(self):
            return {
                "text": "Hello there.",
                "language": "en",
                "words": [
                    {"word": "Hello", "start": 0.2, "end": 0.55},
                    {"word": "there.", "start": 0.6, "end": 1.0},
                ],
            }

    def fake_post(url, **kwargs):
        seen["url"] = url
        seen["data"] = kwargs["data"]
        seen["files"] = kwargs["files"]
        seen["headers"] = kwargs["headers"]
        return Response()

    monkeypatch.setattr(requests, "post", fake_post)
    tr = S.Transcriber(language="en", speech_engine="cohere", cohere_model="cohere-transcribe-2.0-nano")
    assert tr.engine_label.startswith("Cohere")
    out = tr.transcribe(np.zeros(16000 * 2, np.float32), offset=15.0)
    assert [w["w"] for w in out.words] == ["Hello", "there."]
    assert abs(out.words[0]["s"] - 15.2) < 1e-6 and abs(out.words[1]["e"] - 16.0) < 1e-6
    assert seen["url"].endswith("/v2/audio/transcriptions")
    assert ("timestamp_granularities[]", "word") in seen["data"]
    assert seen["headers"]["Authorization"] == "Bearer test-token"
    assert seen["files"]["file"][0] == "audio.wav"
    assert out.text == "Hello there." and out.language == "en"


def test_auto_engine_keeps_whisper_for_unknown_urdu_hindi_or_auto(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "test-token")
    for lang in ("auto", "ur", "hi"):
        tr = S.Transcriber(language=lang, speech_engine="auto")
        assert tr._active_engine == "whisper"
    assert S.Transcriber(language="en", speech_engine="auto")._active_engine == "cohere"


def test_cohere_failure_falls_back_to_whisper(monkeypatch):
    import requests
    monkeypatch.setenv("COHERE_API_KEY", "test-token")
    class Response:
        ok = False
        status_code = 503
        text = "temporarily unavailable"
    monkeypatch.setattr(requests, "post", lambda *a, **k: Response())
    tr = S.Transcriber(language="en", speech_engine="cohere")
    # Avoid loading a real model: the failure still proves the router switches to Whisper.
    monkeypatch.setattr(tr, "_load", lambda: None)
    out = tr.transcribe(np.zeros(16000 * 2, np.float32))
    assert not out.words and tr._active_engine == "whisper" and tr._cohere_failed


def test_deepgram_word_timestamps_and_language(monkeypatch):
    import requests
    monkeypatch.setenv("DEEPGRAM_API_KEY", "deepgram-test-token")
    seen = {}

    class Response:
        ok = True
        status_code = 200
        text = ""

        def json(self):
            return {
                "metadata": {"request_id": "test"},
                "results": {"channels": [{"alternatives": [{
                    "transcript": "Assalam-o-alaikum, hello.",
                    "words": [
                        {"word": "Assalam-o-alaikum", "punctuated_word": "Assalam-o-alaikum,", "start": 0.1, "end": 0.6, "confidence": 0.97},
                        {"word": "hello", "punctuated_word": "hello.", "start": 0.7, "end": 1.0, "confidence": 0.93},
                    ],
                }]}]},
            }

    def fake_post(url, **kwargs):
        seen["url"] = url
        seen.update(kwargs)
        return Response()

    monkeypatch.setattr(requests, "post", fake_post)
    tr = S.Transcriber(language="ur", speech_engine="deepgram")
    assert tr.engine_label.startswith("Deepgram Nova-3")
    out = tr.transcribe(np.zeros(16000 * 2, np.float32), offset=22.0)
    assert [w["w"] for w in out.words] == ["Assalam-o-alaikum,", "hello."]
    assert abs(out.words[0]["s"] - 22.1) < 1e-6
    assert abs(out.words[1]["e"] - 23.0) < 1e-6
    assert seen["url"].endswith("/v1/listen")
    assert seen["params"]["model"] == "nova-3" and seen["params"]["language"] == "ur"
    assert seen["headers"]["Authorization"] == "Token deepgram-test-token"
    assert seen["headers"]["Content-Type"] == "audio/wav"
    assert out.language == "ur"


def test_auto_engine_prefers_deepgram_for_hindi_and_urdu(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-deepgram")
    monkeypatch.setenv("COHERE_API_KEY", "test-cohere")
    for lang in ("ur", "hi", "en"):
        assert S.Transcriber(language=lang, speech_engine="auto")._active_engine == "deepgram"
    # Unknown / mixed-language clips still go to local Whisper in auto mode.
    assert S.Transcriber(language="auto", speech_engine="auto")._active_engine == "whisper"


def test_deepgram_failure_falls_back_to_whisper(monkeypatch):
    import requests
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-token")

    class Response:
        ok = False
        status_code = 503
        text = "temporarily unavailable"

    monkeypatch.setattr(requests, "post", lambda *a, **k: Response())
    tr = S.Transcriber(language="ur", speech_engine="deepgram")
    monkeypatch.setattr(tr, "_load", lambda: None)
    out = tr.transcribe(np.zeros(16000 * 2, np.float32))
    assert not out.words and tr._active_engine == "whisper"


def test_deepgram_routes_only_explicit_supported_language(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-token")
    assert S.Transcriber(language="auto", speech_engine="deepgram")._active_engine == "whisper"
    assert S.Transcriber(language="ur", speech_engine="deepgram")._active_engine == "deepgram"
