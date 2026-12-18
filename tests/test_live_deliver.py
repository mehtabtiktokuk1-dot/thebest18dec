import csv
import json
import re
from pathlib import Path

import pytest

from streamclip import deliver as D
from streamclip import live
from streamclip.config import build_config

ROOT = Path(__file__).resolve().parents[1]


def info(tmp_path, name="clip_01.mp4", **kw):
    v = tmp_path / name
    if "path" not in kw:
        v.write_bytes(b"x" * 2048)
    d = dict(path=str(v), rank=1, score=0.81, start_abs=3725, end_abs=3770, dur=45, layout="split", hook="WAIT FOR IT",
             title="Insane clutch", tags=["#clutch"], why=["chat spike"], w=1080, h=1920, fps=30.0, name=name,
             description="He turned around.")
    d.update(kw)
    return d


def test_registry_blocks_repeats_but_allows_neighbours():
    r = live.Registry()
    r.add(100, 140)
    assert r.overlaps(105, 145) and r.overlaps(100, 140) and r.overlaps(90, 150)
    assert not r.overlaps(142, 180) and not r.overlaps(60, 99)
    assert not r.overlaps(135, 170)                      # only 5 s of overlap: a different moment


def test_describe_has_the_essentials(tmp_path):
    cfg = build_config([], {})
    t = D.describe(info(tmp_path), cfg, "https://example.com/v")
    assert "Insane clutch" in t and "#clutch" in t and "#gaming" in t and "01:02:05" in t and "https://example.com/v" in t


def test_deliver_writes_sidecar_and_skips_unconfigured_targets(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(D.subprocess, "run", lambda *a, **k: calls.append(a))
    D.deliver(info(tmp_path), build_config([], {}), "u")
    assert (tmp_path / "clip_01.txt").exists() and not calls


def test_telegram_and_discord_use_the_right_endpoints(tmp_path, monkeypatch):
    import requests
    posts = []
    monkeypatch.setattr(requests, "post", lambda url, **k: posts.append((url, k)))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "T0KEN")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.test/hook")
    D.deliver(info(tmp_path), build_config([], {}), "u")
    urls = [u for u, _ in posts]
    assert "https://api.telegram.org/botT0KEN/sendVideo" in urls and "https://discord.test/hook" in urls
    big = tmp_path / "big.mp4"
    with open(big, "wb") as f:
        f.truncate(60 * 1024 * 1024)                     # sparse file: over both size limits
    posts.clear()
    D.deliver(info(tmp_path, "big.mp4", path=str(big)), build_config([], {}), "u")
    assert all("files" not in k for _, k in posts) and len(posts) == 2


def test_delivery_errors_never_leak_the_token(tmp_path, monkeypatch, capsys):
    import requests

    def boom(url, **k):
        raise RuntimeError(f"HTTPSConnectionPool: {url} failed")
    monkeypatch.setattr(requests, "post", boom)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SECRET-TOKEN")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    D.deliver(info(tmp_path), build_config([], {}), "u")
    cap = capsys.readouterr()
    assert "SECRET-TOKEN" not in cap.out + cap.err and "telegram error" in cap.out + cap.err


def test_manifest_csv_and_json(tmp_path):
    D.write_manifest(tmp_path, [info(tmp_path), info(tmp_path, "b.mp4", rank=2, hook="NO WAY")])
    rows = list(csv.DictReader(open(tmp_path / "manifest.csv", encoding="utf-8")))
    assert [r["file"] for r in rows] == ["clip_01.mp4", "b.mp4"] and rows[1]["hook"] == "NO WAY"
    assert len(json.loads((tmp_path / "manifest.json").read_text())) == 2
    D.write_manifest(tmp_path / "none", [])              # nothing to write: no crash, no files


# ---- the workflow file must stay in sync with the code
def workflow_text():
    return (ROOT / ".github" / "workflows" / "clipper.yml").read_text(encoding="utf-8")


def workflow_inputs(text):
    block = text.split("workflow_dispatch:", 1)[1].split("\njobs:", 1)[0]
    return re.findall(r"^      ([a-z_]+):\s*$", block, re.M)


def test_workflow_inputs_cover_the_live_dispatch_and_fit_github_limit():
    names = workflow_inputs(workflow_text())
    assert 0 < len(names) <= 25
    assert set(live.WORKFLOW_INPUTS) <= set(names), set(live.WORKFLOW_INPUTS) - set(names)


def test_every_workflow_input_reaches_the_tool_as_an_IN_variable():
    text = workflow_text()
    rename = {"start_time": "start", "end_time": "end"}
    for n in workflow_inputs(text):
        assert re.search(rf"IN_{rename.get(n, n).upper()}:\s*\$\{{\{{\s*(github\.event\.)?inputs\.{n}\s*\}}\}}", text), n
    # and the tool understands those variables
    cfg = build_config([], {"IN_NUM_CLIPS": "3", "IN_START": "00:01:00", "IN_END": "00:02:00"})
    assert cfg.num_clips == 3 and cfg.start == "00:01:00"
