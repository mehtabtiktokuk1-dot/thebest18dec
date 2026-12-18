import numpy as np

from streamclip import layouts as L
from streamclip.config import build_config
from streamclip.faces import Face
from streamclip.visual import VisualAnalysis


SW, SH, SRC_FPS, ANALYSIS_FPS = 1920, 1080, 30.0, 6.0


def make_context(niche, samples, layout='auto'):
    faces = []
    for i in range(samples):
        faces.append([])
    va = VisualAnalysis(
        fps=ANALYSIS_FPS,
        t0=0.0,
        src_w=SW,
        src_h=SH,
        times=np.arange(samples) / ANALYSIS_FPS,
        faces=faces,
        cuts_t=[],
        motion_grid=np.zeros((samples, 9, 16), np.float32),
        motion_total=np.zeros(samples, np.float32),
        flash=np.zeros(samples, np.float32),
        n=samples,
    )
    cfg = build_config(['--niche', niche, '--layout', layout], {})
    n_source = int(round(va.duration * SRC_FPS))
    ctx = L.Ctx(cfg, SW, SH, SRC_FPS, n_source, va, None, np.ones(samples), 1080, 1920)
    return ctx


def face_at(x, y=300, w=150, h=180):
    return Face(float(x), float(y), float(w), float(h), 0.95)


def test_podcast_switches_between_duo_and_solo_and_crossfades_subject_change():
    ctx = make_context('podcast', 60)
    for i in range(60):
        if i < 20:                 # both guests visible
            ctx.va.faces[i] = [face_at(360), face_at(1370)]
        elif i < 40:               # camera cuts to guest A
            ctx.va.faces[i] = [face_at(420 + min(150, (i - 20) * 6))]
        else:                      # then cuts to guest B, in a different screen position
            ctx.va.faces[i] = [face_at(1320 - min(170, (i - 40) * 5))]

    plan = L.plan_layout(ctx)
    a = plan.adaptive
    assert plan.layout == 'adaptive'
    assert a is not None
    assert set(np.unique(a['mode'])).issubset({0, 1, 2})

    # Duo for the two-shot, then solo full-screen crops for each close-up.
    assert np.mean(a['mode'][:85]) == 2
    assert np.mean(a['mode'][110:185]) == 1
    assert np.mean(a['mode'][220:]) == 1
    assert len(a['duo_panels']) == 2
    top, bottom = [a['duo_panels'][tid].dst for tid in a['duo_ids']]
    assert top[1] == 0 and bottom[1] > top[1] + top[3]
    assert top[3] == bottom[3] and abs((bottom[1] - top[3]) - int(0.07 * plan.H)) <= 2

    # The move from guest A to guest B gets a short transition rather than a harsh jump.
    idx = np.flatnonzero(a['transition_from'] >= 0)
    assert len(idx) >= 2
    assert np.any(a['transition_alpha'][idx] < 1.0)
    assert np.all(np.diff(a['transition_alpha'][idx[:5]]) >= 0)


def test_podcast_single_face_is_full_height_and_follows_movement():
    ctx = make_context('podcast', 36)
    for i in range(36):
        x = 240 + i * 18
        ctx.va.faces[i] = [face_at(x)]
    plan = L.plan_layout(ctx)
    assert plan.layout == 'adaptive'
    assert np.all(plan.adaptive['mode'] == 1)
    tid = int(plan.adaptive['solo_id'][100])
    panel = plan.adaptive['solo_panels'][tid]
    # The crop centre follows the subject's rightward movement and remains inside the source.
    assert panel.cx[-1] > panel.cx[0] + 250
    assert np.all(panel.cx - panel.cw / 2 >= -1.5)
    assert np.all(panel.cx + panel.cw / 2 <= SW + 1.5)


def test_irl_uses_same_adaptive_solo_duo_system():
    ctx = make_context('irl', 24)
    for i in range(24):
        ctx.va.faces[i] = [face_at(350), face_at(1350)] if i < 12 else [face_at(820)]
    plan = L.plan_layout(ctx)
    assert plan.layout == 'adaptive'
    assert 2 in plan.adaptive['mode']
    assert 1 in plan.adaptive['mode']


def test_adaptive_compositor_renders_solo_and_duo_frames():
    ctx = make_context('podcast', 24)
    for i in range(24):
        ctx.va.faces[i] = [face_at(350), face_at(1350)] if i < 12 else [face_at(800)]
    plan = L.plan_layout(ctx)
    comp = L.Compositor(plan, SW, SH)
    frame = np.full((SH, SW, 3), 100, np.uint8)
    duo = comp.compose(frame, 10, 10)
    solo = comp.compose(frame, 200, 200)
    assert duo.shape == solo.shape == (1920, 1080, 3)
    assert duo.dtype == solo.dtype == np.uint8


def test_gaming_auto_does_not_crop_to_faces_inside_gameplay():
    ctx = make_context('gaming', 30)
    for i in range(30):
        ctx.va.faces[i] = [face_at(780)]
    plan = L.plan_layout(ctx)
    assert plan.layout in ('fill', 'blur')  # low-motion gameplay may choose the wide/blur variant
    assert plan.layout != 'talk'


def test_unmatched_third_person_shot_uses_solo_speaker_not_empty_wide_crop():
    ctx = make_context('podcast', 60)
    for i in range(60):
        if i < 18:
            ctx.va.faces[i] = [face_at(300), face_at(1320)]
        elif i < 36:
            ctx.va.faces[i] = [face_at(1320), face_at(900)]
        elif i < 48:
            ctx.va.faces[i] = [face_at(330)]
        else:
            ctx.va.faces[i] = [face_at(1280)]
    plan = L.plan_layout(ctx)
    a = plan.adaptive
    # The selected pair cannot describe every two-shot in a three-person clip.
    # The unmatched two-shot must still select one tracked face for a full-screen crop.
    unmatched = a['mode'][100:170]
    assert np.mean(unmatched == 1) > 0.8
    assert np.all(a['solo_id'][100:170] >= 0)
