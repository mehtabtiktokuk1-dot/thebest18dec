import pytest
from streamclip.config import build_config, parse_extra, Config


def cfg(argv=(), env=None):
    return build_config(list(argv), env or {})


def test_defaults_follow_niche_and_style_presets():
    c = cfg()
    assert c.niche == "gaming" and c.style == "hype" and c.caption_style == "pop"
    p = cfg(["--niche", "podcast"])
    assert p.style == "podcast" and p.caption_style == "karaoke" and p.chat is False and p.clip_len == 50


def test_precedence_env_then_cli_then_extra():
    c = cfg(env={"IN_NUM_CLIPS": "7"})
    assert c.num_clips == 7
    c = cfg(["--num-clips", "9"], env={"IN_NUM_CLIPS": "7"})
    assert c.num_clips == 9
    c = cfg(["--num-clips", "9"], env={"IN_NUM_CLIPS": "7", "IN_EXTRA": "num_clips=11 punch=strong"})
    assert c.num_clips == 11 and c.punch == "strong"


def test_explicit_beats_style_preset():
    c = cfg(["--style", "hype", "--caption-style", "karaoke"])
    assert c.caption_style == "karaoke" and c.grade == "pop"


def test_bool_flags_and_negation():
    assert cfg(["--no-captions"]).captions is False
    assert cfg(["--captions"]).captions is True
    assert cfg(env={"IN_HOOK": "false"}).hook is False


def test_parse_extra_handles_quotes_flags_and_dashes():
    d = parse_extra("num-clips=8 --caption-style=karaoke prompt='funny rage moments' deep")
    assert d == {"num_clips": "8", "caption_style": "karaoke", "prompt": "funny rage moments", "deep": "true"}
    assert parse_extra("") == {} and parse_extra(None) == {}


def test_invalid_values_exit_with_a_clear_message():
    with pytest.raises(SystemExit) as e:
        cfg(["--niche", "cooking"])
    assert "niche" in str(e.value)
    with pytest.raises(SystemExit):
        cfg(env={"IN_EXTRA": "no_such_option=1"})


def test_legacy_layout_aliases():
    assert cfg(["--layout", "crop"]).layout == "letterbox"


def test_config_file_is_lowest_of_the_explicit_sources(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('num_clips = 3\nclip_len = 33\ncaption-style = "bold"\n')
    c = cfg(["--config", str(f), "--clip-len", "20"])
    assert c.num_clips == 3 and c.clip_len == 20 and c.caption_style == "bold"
    assert isinstance(c, Config) and c.explicit("clip_len")


def test_shipped_example_config_is_valid():
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "clipper.example.toml"
    c = cfg(["--config", str(p)])
    assert c.niche == "gaming" and c.num_clips == 5 and c.resolution == 1080 and c.loudness == -14.0


def test_help_renders_and_lists_every_option(capsys):
    with pytest.raises(SystemExit) as e:
        cfg(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--url", "--niche", "--num-clips", "--clip-len", "--layout", "--facecam", "--cam-size", "--caption-style",
                 "--whisper-model", "--segment-minutes", "--live-max-minutes", "--auto-continue", "--exact", "--set"):
        assert flag in out, flag
    assert "% of the screen" in out



def test_new_engine_and_detector_config():
    c = cfg(["--niche", "podcast", "--speech-engine", "cohere", "--cohere-model", "cohere-transcribe-2.0",
             "--face-detector", "ensemble", "--post-encode", "handbrake"])
    assert c.speech_engine == "cohere"
    assert c.cohere_model == "cohere-transcribe-2.0"
    assert c.face_detector == "ensemble" and c.post_encode == "handbrake"


def test_deepgram_engine_config():
    c = cfg(["--speech-engine", "deepgram", "--language", "ur"])
    assert c.speech_engine == "deepgram" and c.language == "ur"


def test_audio_language_defaults_to_english_and_can_be_overridden():
    default = cfg([])
    explicit = cfg(["--audio-language", "ur"])
    assert default.audio_language == "en"
    assert explicit.audio_language == "ur"
