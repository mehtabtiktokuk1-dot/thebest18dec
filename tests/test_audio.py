import numpy as np
from streamclip import audio as A
from streamclip.util import SR


def voice(f0, dur, amp=0.2, rng=None):
    """Harmonic 'voiced' signal with a bit of noise."""
    t = np.arange(int(dur * SR)) / SR
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))
    rng = rng or np.random.default_rng(0)
    return (x / 2.5 * amp + rng.standard_normal(len(t)) * amp * 0.03).astype(np.float32)


def test_burst_after_quiet_is_detected():
    rng = np.random.default_rng(1)
    quiet = (rng.standard_normal(SR * 40) * 0.004).astype(np.float32) + voice(130, 40, 0.03)
    shout = voice(420, 1.6, 0.8)
    x = np.concatenate([quiet, shout, quiet[: SR * 30]])
    f = A.analyze_audio(x)
    ex = f.excite
    pk = int(np.argmax(ex)) * f.hop
    assert 39 <= pk <= 42.5
    assert ex[int(40 / f.hop): int(42 / f.hop)].max() > 3 * np.median(ex)


def test_laugh_vs_steady_tone():
    t = np.arange(int(8 * SR)) / SR
    carrier = np.sin(2 * np.pi * 300 * t)
    gate = (np.sin(2 * np.pi * 5 * t) > 0).astype(np.float32)
    laugh = (carrier * gate * 0.3).astype(np.float32)
    steady = (carrier * 0.3).astype(np.float32)
    quiet = np.zeros(SR * 6, np.float32) + 0.002
    fl = A.analyze_audio(np.concatenate([quiet, laugh]))
    fs = A.analyze_audio(np.concatenate([quiet, steady]))
    assert fl.laugh[14:].max() > 0.5
    assert fs.laugh[14:].max() < 0.15


def test_pitch_rise_detected():
    base = voice(130, 40, 0.2)
    high = voice(210, 6, 0.2)
    f = A.analyze_audio(np.concatenate([base, high, base[: SR * 5]]))
    i_hi = int(43 / f.hop)
    assert f.pitch_up[i_hi] > 0.5 and f.pitch_up[int(20 / f.hop)] < 0.2


def test_silence_and_short_inputs_do_not_crash():
    assert A.analyze_audio(np.zeros(100, np.float32)).n == 0
    f = A.analyze_audio(np.zeros(SR * 5, np.float32))
    assert f.silent.all() and f.excite.max() == 0
    assert A.analyze_audio(np.zeros(0, np.int16)).n == 0


def test_sec_slice_summary():
    f = A.analyze_audio(voice(150, 10, 0.3))
    assert len(f.sec("excite")) == 10
    s = f.slice(2, 5)
    assert s.n == 6
    assert set(f.summary(0, 10)) >= {"excite_mean", "excite_max", "laugh"}


def test_stream_matches_batch(tmp_path):
    import subprocess, wave
    x = np.concatenate([voice(140, 30, 0.1), voice(380, 2, 0.8), voice(140, 30, 0.1)])
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    fs = A.analyze_audio_stream(str(p), chunk_s=20)
    fb = A.analyze_audio(x)
    assert abs(fs.n - fb.n) <= 1
    assert abs(int(np.argmax(fs.excite)) - int(np.argmax(fb.excite))) <= 1


def test_yamnet_frontend_shapes():
    x = np.random.default_rng(0).standard_normal(SR * 5).astype(np.float32) * 0.1
    p = A.yamnet_patches(x)
    assert p.shape[1:] == (96, 64) and 9 <= p.shape[0] <= 11
    assert A._mel_matrix().shape == (257, 64)


def test_event_model_with_fake_session():
    class In:  name = "patches"; shape = ["n", 96, 64]
    class Sess:
        def get_inputs(self): return [In()]
        def run(self, _, feed):
            n = feed["patches"].shape[0]
            out = np.zeros((n, 521), np.float32); out[:, 14] = 0.9
            return [out]
    m = A.EventModel(Sess(), {"laugh": (0.9, [14])})
    ev = m.block_scores(np.zeros(SR * 10, np.float32), 20)
    assert ev.shape == (20,) and ev.max() > 0.7
    A._event_state.update(tried=True, model=m)
    try:
        f = A.analyze_audio(voice(150, 10, 0.3), use_events=True)
        assert f.event.max() > 0.7
    finally:
        A._event_state.update(tried=False, model=None)


def test_rolling_median_has_no_edge_bias():
    # A silent first block must not drag the baseline of the first minute (edge padding used to repeat it w/2 times).
    v = np.full(300, -25.0)
    v[0] = -45.0
    med = A._rolling_median(v, 121)
    assert np.all(np.abs(med - (-25.0)) < 0.5)
    f = A._rolling_nanmedian(np.where(np.arange(300) % 7 == 0, np.nan, 200.0), 101)
    assert np.allclose(f, 200.0)


def test_start_of_file_is_not_a_burst():
    rng = np.random.default_rng(3)
    t = np.arange(SR * 60) / SR
    x = voice(140, 60, 0.12, rng)
    x[: SR // 2] = 0                                   # silent first block, steady speech after
    f = A.analyze_audio(x)
    assert f.burst[:20].max() < 0.2
    assert f.excite[:20].max() < 0.5
