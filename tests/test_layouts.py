import numpy as np
from streamclip import layouts as L
from streamclip.config import build_config
from streamclip.faces import Face
from streamclip.visual import VisualAnalysis

SW, SH, FPS = 1280, 720, 30.0


def make_va(n=30, faces=None, motion=None):
    faces = faces if faces is not None else [[] for _ in range(n)]
    grid = np.zeros((n, 9, 16), np.float32) if motion is None else motion
    return VisualAnalysis(fps=6.0, t0=0.0, src_w=SW, src_h=SH, times=np.arange(n) / 6.0, faces=faces, cuts_t=[],
                          motion_grid=grid, motion_total=grid.reshape(n, -1).mean(1), flash=np.zeros(n), n=n)


def ctx_for(va, cam=None, *argv):
    cfg = build_config(list(argv), {})
    n = int(va.duration * FPS)
    return L.Ctx(cfg=cfg, sw=SW, sh=SH, fps=FPS, n=n, va=va, cam=cam,
                 speech=np.ones(va.n), W=1080, H=1920)


CAM = {"rect": (0.77, 0.76, 0.99, 0.98), "face": (0.88, 0.86), "auto": True}


def cam_faces(n):
    # a 140px face centred inside the bottom-right camera rectangle
    return [[Face(x=1050, y=570, w=110, h=120)] for _ in range(n)]


def test_canvas_is_always_even_9_16():
    for res in (1080, 1440):
        w, h = L.canvas_size(build_config(["--resolution", str(res)], {}))
        assert w == res and h % 2 == 0 and abs(h / w - 16 / 9) < 0.01


def test_auto_layout_splits_when_a_face_sits_in_the_cam_rect():
    c = ctx_for(make_va(faces=cam_faces(30)), CAM)
    plan = L.plan_layout(c)
    assert plan.layout == "split"
    assert len(plan.panels) == 2
    # panels tile the canvas without overlap and without leaving the canvas
    top, bot = sorted((p.dst for p in plan.panels), key=lambda d: d[1])
    (x0, y0, w0, h0), (x1, y1, w1, h1) = top, bot
    assert x0 == x1 == 0 and w0 == w1 == plan.W
    assert y0 == 0 and y0 + h0 <= y1 + 2 and y1 + h1 <= plan.H + 2
    assert 0.25 <= h0 / plan.H <= 0.45                                          # webcam strip on top, game below


def test_no_cam_no_faces_falls_back_to_fill_or_blur():
    plan = L.plan_layout(ctx_for(make_va(), None))
    assert plan.layout in ("fill", "blur", "letterbox")


def test_explicit_split_without_a_cam_falls_back_with_a_warning():
    plan = L.plan_layout(ctx_for(make_va(), None, "--layout", "split"))
    assert plan.layout != "split"


def test_explicit_fill_never_turns_into_blur():
    plan = L.plan_layout(ctx_for(make_va(), None, "--layout", "fill"))
    assert plan.layout == "fill"


def test_letterbox_is_a_centred_4x5_crop():
    plan = L.plan_layout(ctx_for(make_va(), None, "--layout", "letterbox"))
    assert plan.layout == "letterbox"
    p = plan.panels[0]
    assert abs(p.dst[3] / p.dst[2] - 1.25) < 0.01
    assert np.allclose(p.cw, SH * 0.8, atol=2) and np.allclose(p.cx, SW / 2, atol=1)


def test_windows_stay_inside_the_source_frame():
    plan = L.plan_layout(ctx_for(make_va(faces=cam_faces(30)), CAM))
    for p in plan.panels:
        dw, dh = p.dst[2], p.dst[3]
        ch = p.cw * dh / dw
        assert np.all(p.cx - p.cw / 2 >= -1.5) and np.all(p.cx + p.cw / 2 <= SW + 1.5), p.name
        assert np.all(p.cy - ch / 2 >= -1.5) and np.all(p.cy + ch / 2 <= SH + 1.5), p.name


def test_layout_info_is_in_ass_coordinates():
    plan = L.plan_layout(ctx_for(make_va(faces=cam_faces(30)), CAM))
    c2 = ctx_for(make_va(faces=cam_faces(30)), CAM, "--resolution", "1440")
    c2.W, c2.H = L.canvas_size(c2.cfg)
    plan2 = L.plan_layout(c2)
    a, b = plan.layout_info(), plan2.layout_info()
    assert a["layout"] == b["layout"] == "split"
    keys = [k for k in ("caption_y", "hook_y") if k in a]
    assert keys, a
    for k in keys:                                                              # same place in 1080x1920 ASS units
        assert 0 < a[k] < 1920 and abs(a[k] - b[k]) < 25, (k, a, b)


def test_warp_window_identity_and_shift():
    rng = np.random.default_rng(0)
    img = (rng.random((200, 300, 3)) * 255).astype(np.uint8)
    out = L.warp_window(img, 150, 100, 300, 300, 200)
    assert out.shape == (200, 300, 3) and np.abs(out.astype(int) - img.astype(int)).mean() < 1.0
    out = L.warp_window(img, 100, 100, 100, 50, 50)                              # 2x downscale of a sub-window
    assert out.shape == (50, 50, 3)


def test_hide_rect_removes_detail_inside_only():
    rng = np.random.default_rng(1)
    img = (rng.random((200, 300, 3)) * 255).astype(np.uint8)
    out = L.hide_rect(img.copy(), (100, 60, 200, 140))
    inner = out[70:130, 110:190].astype(float)
    assert inner.std() < 0.3 * img[70:130, 110:190].std()
    assert np.array_equal(out[:40], img[:40]) and np.array_equal(out[:, :60], img[:, :60])


def test_compositor_renders_every_layout_shape():
    for argv, cam, faces in [((), CAM, cam_faces(30)), (("--layout", "pip"), CAM, cam_faces(30)),
                             (("--layout", "letterbox"), None, None), (("--layout", "fill"), None, None)]:
        va = make_va(faces=faces)
        c = ctx_for(va, cam, *argv)
        plan = L.plan_layout(c)
        comp = L.Compositor(plan, SW, SH)
        frame = np.full((SH, SW, 3), 90, np.uint8)
        out = comp.compose(frame, 0, 0)
        assert out.shape == (plan.H, plan.W, 3) and out.dtype == np.uint8
        out2 = comp.compose(frame, 10 ** 6, 10 ** 6)                              # indices clamp, never raise
        assert out2.shape == out.shape


def test_speech_from_audio_follows_voice_activity():
    sr = 48000
    a = np.zeros(sr * 4, np.float32)
    a[sr:sr * 2] = np.sin(np.arange(sr) * 0.3) * 0.3
    s = L.speech_from_audio(a, 24, 6.0, sr)
    assert s[8:11].mean() > 0.8 and s[0:4].mean() < 0.2 and s[18:].mean() < 0.2
    assert np.all(L.speech_from_audio(a[:100], 5, 6.0, sr) == 1)
