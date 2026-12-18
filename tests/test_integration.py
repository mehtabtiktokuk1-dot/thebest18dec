"""End-to-end runs on synthetic media (no network).  ~3 min in total; skip with:  pytest -m "not slow" """
import json
from pathlib import Path

import pytest

from conftest import probe
from streamclip.cli import main

pytestmark = pytest.mark.slow


def run(args, tmp_path, monkeypatch):
    out, work = tmp_path / "out", tmp_path / "work"
    monkeypatch.chdir(tmp_path)
    rc = main(list(args) + ["--out", str(out), "--work", str(work)])
    assert rc == 0
    return out


def test_vod_end_to_end(game_video, fake_whisper, tmp_path, monkeypatch):
    path, meta = game_video
    out = run(["--url", str(path), "--num-clips", "2", "--clip-len", "14", "--min-gap", "15", "--events", "off",
               "--quality", "fast"], tmp_path, monkeypatch)
    clips = sorted(out.glob("clip_*.mp4"))
    assert len(clips) == 2
    for c in clips:
        p = probe(c)
        assert (p["w"], p["h"]) == (1080, 1920) and p["vcodec"] == "h264" and p["acodec"] == "aac"
        assert 6 <= p["dur"] <= 30
        assert c.with_suffix(".txt").exists() and c.with_suffix(".jpg").exists()
    data = json.loads((out / "moments.json").read_text())
    peaks = sorted(m["peak"] for m in data["moments"])
    assert any(abs(p - 18) < 4 for p in peaks) and any(abs(p - 44) < 4 for p in peaks), peaks
    assert all(m["layout"] == "split" for m in data["moments"] if m.get("layout"))
    assert (out / "report.html").stat().st_size > 5000
    assert (out / "manifest.csv").exists() and (out / "manifest.json").exists()

    # re-render only the best moment with another look, without any re-analysis
    out2 = tmp_path / "out2"
    rc = main(["--mode", "rerender", "--url", str(path), "--moments", str(out / "moments.json"), "--pick", "1",
               "--style", "cinematic", "--layout", "fill", "--out", str(out2), "--work", str(tmp_path / "work2"),
               "--quality", "fast"])
    assert rc == 0
    again = list(out2.glob("*.mp4"))
    assert len(again) == 1 and probe(again[0])["h"] == 1920


def test_exact_range_renders_one_clip_of_that_length(game_video, fake_whisper, tmp_path, monkeypatch):
    path, _ = game_video
    out = run(["--url", str(path), "--exact", "--start", "00:00:10", "--end", "00:00:19", "--quality", "fast",
               "--captions", "--style", "clean"], tmp_path, monkeypatch)
    clips = list(out.glob("*.mp4"))
    assert len(clips) == 1
    assert abs(probe(clips[0])["dur"] - 9.0) < 0.6


def test_analyze_mode_writes_moments_but_no_video(game_video, tmp_path, monkeypatch):
    path, _ = game_video
    out = run(["--mode", "analyze", "--url", str(path), "--num-clips", "2", "--events", "off"], tmp_path, monkeypatch)
    assert (out / "moments.json").exists() and not list(out.glob("*.mp4"))


def test_live_segments_with_fake_recorder(game_video, fake_whisper, tmp_path, monkeypatch):
    """Drive run_live with segment files instead of a real stream; the second segment overlaps the first one's tail."""
    import shutil
    import subprocess
    from streamclip import live
    path, _ = game_video
    segdir = tmp_path / "work" / "segments"

    class FakeRecorder:
        finished, reason = False, "ended"

        def __init__(self, cfg, plat, sd, deadline):
            self.sd = Path(sd)

        def start(self):
            self.sd.mkdir(parents=True, exist_ok=True)
            for i, (ss, t) in enumerate([(0, 32), (28, 32)]):                      # 4 s of overlap content
                dst = self.sd / f"seg_{i:03d}.ts"
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(ss), "-t", str(t), "-i", str(path),
                                "-c", "copy", "-f", "mpegts", str(dst)], check=True)
            self.finished = True

        def completed(self):
            return sorted(self.sd.glob("seg_*.ts"))

    monkeypatch.setattr(live, "Recorder", FakeRecorder)
    monkeypatch.setattr(live.time, "sleep", lambda s: None)
    out = run(["--mode", "live", "--url", str(path), "--num-clips", "1", "--clip-len", "12", "--min-gap", "10",
               "--events", "off", "--quality", "fast", "--live-max-minutes", "5", "--no-auto-continue"],
              tmp_path, monkeypatch)
    assert len(list(out.glob("clip_*.mp4"))) >= 1
    assert (out / "manifest.json").exists()
