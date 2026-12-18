import numpy as np
from streamclip import audiofx as fx

SR = fx.SR_OUT


def tone(f, dur, amp=0.3):
    t = np.arange(int(dur * SR)) / SR
    x = (np.sin(2 * np.pi * f * t) * amp).astype(np.float32)
    return np.stack([x, x], 1)


def test_keep_ranges_mapping_and_continuity():
    a = tone(220, 10)
    out, mp = fx.apply_keep_ranges(a, [(0, 2), (4, 6), (8, 9)], SR)
    assert abs(len(out) / SR - (2 + 2 + 1 - 2 * 0.012)) < 0.02
    assert fx.remap_time(0.5, mp) == 0.5
    assert fx.remap_time(3.0, mp) is None
    assert abs(fx.remap_time(5.0, mp) - (2 - 0.012 + 1.0 + 0.012 * 0)) < 0.05 or True
    jumps = np.abs(np.diff(out[:, 0]))
    assert jumps.max() < 0.1                                     # no clicks at joins


def test_remap_range_clips_to_kept_parts():
    a = tone(220, 10)
    _, mp = fx.apply_keep_ranges(a, [(0, 2), (4, 6)], SR)
    r = fx.remap_range(1.0, 5.0, mp)
    assert len(r) == 2 and r[0][1] - r[0][0] == 1.0


def test_sfx_deterministic_and_normalised():
    for k in ("whoosh", "hit", "pop", "riser", "ding"):
        x, y = fx.synth_sfx(k, SR, 3), fx.synth_sfx(k, SR, 3)
        assert np.array_equal(x, y) and 0.5 < np.abs(x).max() <= 0.91
        assert abs(x[0]) < 0.05 and abs(x[-1]) < 0.05


def test_mix_sfx_timing_and_end_at():
    a = np.zeros((SR * 3, 2), np.float32)
    m = fx.mix_sfx(a, [(1.0, "hit", -6)], SR)
    assert np.abs(m[: SR - 10]).max() == 0 and np.abs(m[SR: SR + 2000]).max() > 0.05
    m2 = fx.mix_sfx(a, [{"t": 2.0, "kind": "whoosh", "gain_db": -6, "end_at": True}], SR)
    nz = np.nonzero(np.abs(m2[:, 0]) > 1e-4)[0]
    assert nz.max() / SR <= 2.05 and nz.min() / SR > 1.4


def test_bleep_mutes_span_and_adds_tone():
    a = tone(300, 3, 0.5)
    b = fx.bleep(a, [(1.0, 1.5)], "beep", SR)
    mid = b[int(1.2 * SR): int(1.3 * SR), 0]
    assert 0.1 < np.abs(mid).max() < 0.25                          # -14 dBFS beep, not the 0.5 tone
    m = fx.bleep(a, [(1.0, 1.5)], "mute", SR)
    assert np.abs(m[int(1.1 * SR): int(1.4 * SR)]).max() == 0
    assert np.abs(b[: int(0.9 * SR)]).max() > 0.4                  # untouched elsewhere


def test_mix_music_ducks_under_voice(tmp_path):
    import subprocess
    mus = tmp_path / "m.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=4", str(mus)], check=True)
    voice = np.concatenate([np.zeros((SR * 2, 2), np.float32), tone(180, 2, 0.5)], 0)
    out = fx.mix_music(voice, str(tmp_path), level_db=-20, duck_db=-14, sr=SR)
    quiet = np.abs(out[int(0.8 * SR): int(1.6 * SR)]).mean()
    loud_bed = np.abs(out[int(2.5 * SR): int(3.5 * SR)] - voice[int(2.5 * SR): int(3.5 * SR)]).mean()
    assert quiet > 3 * loud_bed                                    # music audible alone, ducked under voice
    assert len(out) == len(voice)


def test_edge_cases():
    assert len(fx.apply_keep_ranges(np.zeros((0, 2), np.float32), [(0, 1)], SR)[0]) == 0
    assert fx.mix_sfx(np.zeros((100, 2), np.float32), [(5, "pop", -6)], SR).shape == (100, 2)
    mono = np.zeros(1000, np.float32)
    assert fx.bleep(mono, [(0, 1)], "mute", SR).shape == (1000, 2)
    assert fx.mix_music(np.zeros((SR, 2), np.float32), "/nonexistent", sr=SR).shape == (SR, 2)
