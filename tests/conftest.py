import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PHRASES = ("oh my god no way that was insane did you see that clutch let's go absolutely unreal what a play "
           "he just turned around and shot through the wall while the whole team was screaming at me honestly "
           "never seen anything like it chat is going crazy right now clip it quick before they run away").split()


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height:format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True)
    d = json.loads(r.stdout)
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), {})
    a = next((s for s in d["streams"] if s["codec_type"] == "audio"), {})
    return {"w": v.get("width"), "h": v.get("height"), "vcodec": v.get("codec_name"), "acodec": a.get("codec_name"),
            "dur": float(d["format"]["duration"])}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """No delivery targets, no LLM keys, no config files picked up from the cwd."""
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "DISCORD_WEBHOOK_URL", "GH_TOKEN", "GITHUB_REPOSITORY",
              "COHERE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
              "GROQ_API_KEY", "OPENROUTER_API_KEY", "PROXY_URL", "IN_EXTRA", "IN_URL"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture()
def fake_whisper(monkeypatch):
    """Deterministic stand-in for faster-whisper (the real model needs a download)."""
    from streamclip import speech as S

    def transcribe(self, samples, offset=0.0, prompt=None):
        n = len(samples) / 16000.0
        words, t, i = [], 0.2, int(offset * 2.5) % len(PHRASES)
        while t < n - 0.5:
            words.append({"w": PHRASES[i % len(PHRASES)], "s": offset + t, "e": offset + t + 0.32})
            t += 0.4
            i += 1
        return S.Transcript(text=" ".join(w["w"] for w in words), words=words,
                            segments=[{"s": offset, "e": offset + n, "text": " ".join(w["w"] for w in words)}],
                            language="en")

    monkeypatch.setattr(S.Transcriber, "transcribe", transcribe)


@pytest.fixture(scope="session")
def game_video(tmp_path_factory):
    """60 s fake stream with a webcam in the corner and loud moments at 18 s and 44 s."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    from streamclip.synth import make_game_video
    d = tmp_path_factory.mktemp("synth")
    path = d / "stream.mp4"
    meta = make_game_video(path, dur=60, w=960, h=540, fps=30, cam=True, burst_at=[18, 44], work=d)
    return path, meta
