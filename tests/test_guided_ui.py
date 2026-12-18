import pytest


def test_selected_niche_hides_other_panels_and_filters_styles():
    pytest.importorskip("gradio")
    import ui

    expected = {
        "gaming": (0, {"hype", "cinematic", "minimal"}),
        "podcast": (1, {"podcast", "clean", "cinematic", "minimal"}),
        "irl": (2, {"clean", "hype", "cinematic", "minimal"}),
        "general": (3, {"clean", "cinematic", "minimal"}),
    }
    for niche, (visible_index, styles) in expected.items():
        result = ui._show_options("https://example.com/video", niche)
        assert [bool(x.get("visible")) for x in result[:4]] == [i == visible_index for i in range(4)]
        assert result[4].get("visible") is True
        assert set(result[5].get("choices")) == styles | {"auto"}


def test_no_link_keeps_niche_settings_hidden():
    pytest.importorskip("gradio")
    import ui
    result = ui._show_options("", "gaming")
    assert all(x.get("visible") is False for x in result[:5])
    assert "Paste a link" in result[-1]


def test_guided_ui_only_sends_selected_niche_specific_values():
    pytest.importorskip("gradio")
    import ui
    from streamclip.config import parse_extra

    base = dict(face_detector="ensemble", speech_engine="auto", cohere_model="cohere-transcribe-2.0-nano",
                post_encode="off", track=True, deep="auto", events="auto", tighten="auto")
    gaming = parse_extra(ui.build_extra("gaming", **base))
    podcast = parse_extra(ui.build_extra("podcast", **base))
    irl = parse_extra(ui.build_extra("irl", **base))
    assert "deep" not in gaming and "events" not in gaming and "tighten" not in gaming
    assert podcast["deep"] == "auto" and podcast["tighten"] == "auto" and "events" not in podcast
    assert irl["deep"] == "auto" and irl["events"] == "auto" and irl["tighten"] == "auto"
    assert gaming["audio_language"] == podcast["audio_language"] == irl["audio_language"] == "en"


def test_guided_ui_audio_track_is_independent_from_transcription_language():
    pytest.importorskip("gradio")
    import ui
    from streamclip.config import parse_extra

    cmd = ui.local_command(
        "https://www.youtube.com/watch?v=demo", "podcast", "auto", "auto", 5, 50, "", "ur", "base",
        "auto", 1080, True, True, "auto", "auto", 25, "auto", "ensemble", "auto",
        "cohere-transcribe-2.0-nano", "off", True, "auto", "auto", "auto", audio_language="en"
    )
    extra = cmd[cmd.index("--set") + 1]
    parsed = parse_extra(extra)
    assert "--language" in cmd and cmd[cmd.index("--language") + 1] == "ur"
    assert parsed["audio_language"] == "en"
