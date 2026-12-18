import numpy as np
from streamclip import camera as C
from streamclip import faces as F


def test_deadzone_holds_still_and_smooths_noise():
    fps, n = 30, 300
    rng = np.random.default_rng(0)
    ts = np.arange(0, 10, 1 / 6)
    tg = np.stack([960 + rng.normal(0, 12, len(ts)), 540 + rng.normal(0, 8, len(ts))], 1)
    cx, cy, cuts = C.plan_camera(ts, tg, n, fps, win_w=608, win_h=1080)
    assert cuts == [] and np.ptp(cx) < 5 and np.ptp(cy) < 5                 # jitter inside dead-zone is ignored


def test_follows_real_move_smoothly_and_early():
    fps, n = 30, 300
    ts = np.arange(0, 10, 1 / 6)
    x = np.where(ts < 5, 900.0, 1050.0)                                      # moves by 150 px (~25 % of window)
    tg = np.stack([x, np.full_like(x, 540.0)], 1)
    cx, _, cuts = C.plan_camera(ts, tg, n, fps, win_w=608, win_h=1080)
    assert cuts == []
    assert cx[0] < 920 and cx[-1] > 1030
    v = np.abs(np.diff(cx))
    assert v.max() < 12                                                      # no whip: bounded px/frame
    assert C.jitter(cx) < 0.5


def test_big_sustained_jump_becomes_hard_cut():
    fps, n = 30, 300
    ts = np.arange(0, 10, 1 / 6)
    x = np.where(ts < 5, 400.0, 1500.0)
    tg = np.stack([x, np.full_like(x, 540.0)], 1)
    cx, _, cuts = C.plan_camera(ts, tg, n, fps, win_w=608, win_h=1080)
    assert len(cuts) == 1 and abs(cuts[0] - 150) < 20
    assert abs(cx[cuts[0] - 1] - 400) < 40 and abs(cx[cuts[0] + 1] - 1500) < 40   # instant, no swoop in between


def test_scene_cuts_reset_the_camera():
    fps, n = 30, 120
    ts = np.arange(0, 4, 1 / 6)
    x = np.where(ts < 2, 300.0, 1600.0)
    tg = np.stack([x, np.full_like(x, 540.0)], 1)
    cx, _, cuts = C.plan_camera(ts, tg, n, fps, 608, 1080, cuts_t=[2.0])
    assert 60 in cuts and abs(cx[61] - 1600) < 30


def test_clamp_window():
    cx, cy = C.clamp_window(np.array([0.0, 2000.0]), np.array([0.0, 2000.0]), 600, 1000, (0, 0, 1920, 1080))
    assert cx[0] == 300 and cx[1] == 1620 and cy[0] == 500 and cy[1] == 580


def test_tracker_associates_and_picks_speaker():
    fps = 6
    n = 60
    dets = []
    for i in range(n):
        a = F.Face(200 + i * 0.5, 300, 120, 140)
        b = F.Face(1300 - i * 0.5, 320, 120, 140)
        dets.append([a, b])
    tr = F.build_tracks(dets)
    assert len(tr) == 2 and all(t.n == n for t in tr)
    # speaker A moves their mouth in the first half, B in the second
    rng = np.random.default_rng(0)
    for t in tr:
        left = t.obs[0][1].cx < 800
        for i, f in t.obs:
            active = (i < 30) == left
            f.thumb = (rng.integers(0, 255, (12, 24)) if active else np.full((12, 24), 120)).astype(np.uint8)
    acts = {t.id: F.mouth_activity(t, n) for t in tr}
    spk = F.pick_speaker(tr, acts, np.ones(n), fps)
    left_id = [t.id for t in tr if t.obs[0][1].cx < 800][0]
    right_id = 1 - left_id
    assert spk[10] == left_id and spk[-1] == right_id
    assert sum(1 for a, b in zip(spk, spk[1:]) if a != b) == 1              # exactly one switch, no ping-pong


def test_cam_rect_parse_and_estimate():
    assert F.parse_cam_rect("0.7,0.6,0.3,0.4")["rect"] == (0.7, 0.6, 1.0, 1.0)
    assert F.parse_cam_rect("garbage") is None and F.parse_cam_rect("") is None
    r = F.estimate_cam_rect((1500, 700, 140, 170), 1920, 1080)
    assert r[2] <= 1920 and r[3] <= 1080 and r[0] < 1500 and r[1] < 700 and r[2] > 1640
