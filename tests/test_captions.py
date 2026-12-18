import re
from streamclip import captions as C
from streamclip.config import build_config


def words(text, t0=0.0, dt=0.35):
    out, t = [], t0
    for w in text.split():
        out.append({"w": w, "s": t, "e": t + dt * 0.85})
        t += dt
    return out


def cfg(*argv):
    return build_config(list(argv), {})


def test_grouping_never_splits_words_and_respects_limits():
    ws = words("this is honestly the craziest thing I have ever seen in my life. wow! no way, really")
    groups = C.group_words(ws, max_words=3, max_chars=18)
    flat = [w["w"] for g in groups for w in g]
    assert flat == [w["w"] for w in ws]
    assert all(len(g) <= 3 for g in groups)
    assert all(len(" ".join(w["w"] for w in g)) <= 18 or len(g) == 1 for g in groups)
    # a sentence end always closes a group
    for g in groups[:-1]:
        for w in g[:-1]:
            assert not w["w"].endswith((".", "!", "?"))


def test_pause_starts_a_new_group():
    ws = words("hello there") + words("friend", t0=3.0)
    assert len(C.group_words(ws, max_words=5, max_chars=40)) == 2


def test_every_style_builds_valid_ass():
    ws = words("you will not believe what just happened right here in front of everyone")
    for style in C.CAPTION_STYLES:
        c = cfg("--caption-style", style)
        ass = C.build_ass(ws, "WAIT FOR IT", 6.0, c, {"layout": "fill", "caption_y": 1210, "hook_y": 330})
        assert "[Script Info]" in ass and "PlayResX: 1080" in ass and "PlayResY: 1920" in ass
        assert "[Events]" in ass and ass.count("Dialogue:") >= 3, style
        for line in re.findall(r"^Dialogue: (.*)$", ass, re.M):
            parts = line.split(",", 9)
            assert len(parts) == 10, (style, line[:80])
            for k in (1, 2):                                                    # Start,End: H:MM:SS.cc
                assert re.fullmatch(r"\d:\d\d:\d\d\.\d\d", parts[k]), (style, parts[k])


def test_captions_stay_in_safe_zone_and_hook_clear_of_it():
    ass = C.build_ass(words("one two three four five six"), "BIG HOOK", 5.0, cfg("--caption-style", "pop"),
                      {"layout": "fill"})
    ys = {}
    for style, y in re.findall(r"^Dialogue: [^,]*,[^,]*,[^,]*,(\w+),.*?\\pos\(\d+,(\d+)\)", ass, re.M):
        ys.setdefault(style, []).append(int(y))
    assert "Cap" in ys and any(k.startswith("Hook") for k in ys)
    assert all(0.55 * 1920 <= y <= 0.74 * 1920 for y in ys["Cap"])             # above the bottom UI zone
    hook = [y for k, v in ys.items() if k.startswith("Hook") for y in v]
    assert all(0.10 * 1920 <= y <= 0.40 * 1920 for y in hook)


def test_special_characters_are_escaped():
    ass = C.build_ass(words("{bad} tags \\N and 100% real"), "A {B} C", 4.0, cfg(), {"layout": "fill"})
    body = "\n".join(l for l in ass.splitlines() if l.startswith("Dialogue"))
    assert "{bad}" not in body.replace("{\\", "")  # user braces never leak into override tags


def test_empty_and_tiny_inputs_do_not_crash():
    assert "[Events]" in C.build_ass([], "", 3.0, cfg(), None)
    assert "[Events]" in C.build_ass(words("hi"), "", 0.1, cfg(), None)


def test_ass_filter_escapes_paths(tmp_path):
    p = tmp_path / "we:ird 'name'.ass"
    p.write_text("x")
    f = C.ass_filter(p)
    assert f.startswith("ass=") and "fontsdir" in f


def _dialogues(ass, style="Cap"):
    return [l.split(",", 9)[9] for l in ass.splitlines() if l.startswith("Dialogue") and l.split(",", 4)[3] == style]


def _plain(line):
    return re.sub(r"\{[^}]*\}", "", line).strip()


def test_rtl_groups_are_written_in_reverse_with_every_word_in_its_own_run():
    ass = C.build_ass(words("یہ بہت ہی زبردست"), "", 4.0, cfg("--caption-style", "pop"), {"layout": "fill"})
    first = _dialogues(ass)[0]
    assert _plain(first).split() == ["ہی", "بہت", "یہ"]                          # libass lays runs out left to right
    scales = re.findall(r"\\fscx([\d.]+)", first.split("}", 1)[1])
    assert scales[0] != scales[1] and scales[1] != scales[2]                    # neighbours never share identical tags


def test_rtl_minimal_and_karaoke_use_the_same_ordering():
    ass = C.build_ass(words("یہ بہت ہی"), "", 4.0, cfg("--caption-style", "karaoke"), {"layout": "fill"})
    body = _dialogues(ass)[0]
    assert "\\kf" not in body and _plain(body).split() == ["ہی", "بہت", "یہ"]


def test_latin_and_devanagari_keep_spoken_order_and_plain_tags():
    for text in ("one two three", "यह बहुत शानदार"):
        for style in ("pop", "minimal"):
            ass = C.build_ass(words(text), "", 4.0, cfg("--caption-style", style), {"layout": "fill"})
            last = _plain(_dialogues(ass)[-1]).split()
            assert [w.lower() for w in last] == text.split()
            assert "100.5" not in ass


def test_box_style_resets_the_box_colour_after_an_emphasised_word():
    ass = C.build_ass(words("insane honestly now"), "", 4.0, cfg("--caption-style", "box"), {"layout": "fill"},
                      emphasis_words=["insane"])
    ev = _dialogues(ass)[-1]
    assert ev.lower().index("insane") < ev.lower().index("honestly")
    emph_box = ev.split("INSANE" if "INSANE" in ev else "insane")[0]
    tail = ev[len(emph_box):]
    assert tail.count("\\3c") >= 2                                              # every later word restores the plain box
