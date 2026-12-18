from pathlib import Path
from types import SimpleNamespace
from streamclip import media


def test_handbrake_post_encode_replaces_only_after_success(tmp_path, monkeypatch):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"ffmpeg-render" * 100)
    monkeypatch.setattr(media.shutil, "which", lambda name: "/usr/bin/HandBrakeCLI")

    def fake_run(cmd, **kwargs):
        out = Path(cmd[cmd.index("-o") + 1])
        out.write_bytes(b"handbrake-render" * 100)
        assert "--crop" in cmd and "0:0:0:0" in cmd
        assert "--optimize" in cmd
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    before = source.read_bytes()
    result = media.handbrake_post_encode(source, quality=19)
    assert result == source and source.read_bytes() != before
    assert not list(tmp_path.glob("*.handbrake-tmp.mp4"))


def test_handbrake_selected_but_missing_cli_fails_clearly(tmp_path, monkeypatch):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"fake" * 100)
    monkeypatch.setattr(media.shutil, "which", lambda name: None)
    try:
        media.handbrake_post_encode(source)
    except RuntimeError as exc:
        assert "HandBrakeCLI is not installed" in str(exc)
    else:
        raise AssertionError("expected clear missing CLI error")


def test_youtube_format_selector_pins_requested_audio_language():
    assert "ba[language^=en]" in media.yt_format_selector(1080, "en", "youtube")
    assert "ba[language^=es]" not in media.yt_format_selector(1080, "en", "youtube")
    # Every fallback branch stays pinned to English; there is no unfiltered best-audio fallback.
    selector = media.yt_format_selector(1080, "en", "youtube")
    assert "/ba" not in selector and "[language^=en]" in selector
    assert "ba" in media.yt_format_selector(1080, "auto", "youtube")
    assert "[language^=" not in media.yt_format_selector(1080, "en", "twitch")


def test_direct_inputs_requests_language_and_keeps_video_first(monkeypatch):
    import json
    from types import SimpleNamespace

    seen = {}
    payload = {"requested_formats": [
        {"url": "https://cdn/video", "vcodec": "avc1", "width": 1920, "height": 1080, "format_id": "v1"},
        {"url": "https://cdn/audio-en", "vcodec": "none", "acodec": "opus", "language": "en-US", "format_id": "a-en"},
    ]}

    def fake_ytdlp(args, plat, clients=None):
        seen["args"] = args
        seen["clients"] = clients
        return SimpleNamespace(stdout=json.dumps(payload))

    monkeypatch.setattr(media, "ytdlp", fake_ytdlp)
    media._DIRECT.clear()
    result = media.direct_inputs("https://youtube.com/watch?v=demo", "youtube", 1080, "en")
    assert [x["url"] for x in result] == ["https://cdn/video", "https://cdn/audio-en"]
    selector = result and seen["args"][seen["args"].index("-f") + 1]
    assert "ba[language^=en]" in selector


def test_direct_inputs_retries_all_player_clients_but_never_changes_language(monkeypatch):
    from types import SimpleNamespace
    calls = []

    def fake_ytdlp(args, plat, clients=None):
        calls.append((args, clients))
        if clients is None:
            raise RuntimeError("Requested format is not available")
        return SimpleNamespace(stdout='{}')

    monkeypatch.setattr(media, "ytdlp", fake_ytdlp)
    media._DIRECT.clear()
    try:
        media.direct_inputs("https://youtube.com/watch?v=demo-missing", "youtube", 1080, "en")
    except media.AudioTrackUnavailable as exc:
        assert "No other language was substituted" in str(exc)
    else:
        raise AssertionError("expected missing English track to stop")
    assert len(calls) == 2 and calls[1][1] == ["all"]
    assert all("ba[language^=en]" in call[0][call[0].index("-f") + 1] for call in calls)


def test_direct_inputs_rejects_mislabeled_wrong_language_stream(monkeypatch):
    import json
    from types import SimpleNamespace

    payload = {"requested_formats": [
        {"url": "https://cdn/video", "vcodec": "avc1", "format_id": "v1"},
        {"url": "https://cdn/audio-es", "vcodec": "none", "acodec": "opus", "language": "es", "format_id": "a-es"},
    ]}
    monkeypatch.setattr(media, "ytdlp", lambda *a, **k: SimpleNamespace(stdout=json.dumps(payload)))
    media._DIRECT.clear()
    try:
        media.direct_inputs("https://youtube.com/watch?v=demo-mismatch", "youtube", 1080, "en")
    except media.AudioTrackUnavailable as exc:
        assert "returned audio language 'es'" in str(exc)
    else:
        raise AssertionError("mislabeled Spanish audio must be rejected")
