"""Getting finished clips to the user: sidecar text/json, GitHub release upload, Telegram, Discord, manifest."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from pathlib import Path

from .util import dumps, log, sec_to_hms, warn

RELEASE_TAG = f"clips-{os.getenv('GITHUB_RUN_ID', 'local')}"
_release_ready = False

DEFAULT_TAGS = {"gaming": ["#gaming", "#shorts", "#clips"], "irl": ["#irl", "#shorts", "#viral"],
                "podcast": ["#podcast", "#shorts", "#clips"], "general": ["#shorts", "#viral"]}


def _scrub(e, *secrets):
    """Error text without credentials (the Telegram token is part of the URL and can end up in exception messages)."""
    t = str(e)
    for sec in secrets:
        if sec:
            t = t.replace(sec, "***")
    return t[:120]


def gh_ready():
    return bool(shutil.which("gh") and os.getenv("GH_TOKEN") and os.getenv("GITHUB_REPOSITORY"))


def describe(info, cfg, source_url=""):
    tags = list(info.get("tags") or [])
    for t in DEFAULT_TAGS.get(cfg.niche, []):
        if t not in tags and len(tags) < 6:
            tags.append(t)
    lines = [info.get("title") or info.get("hook") or info["name"], " ".join(tags), ""]
    if info.get("description"):
        lines += [info["description"], ""]
    lines.append(f"Hook: {info.get('hook', '')}")
    lines.append(f"Source time: {sec_to_hms(info.get('start_abs', 0))} - {sec_to_hms(info.get('end_abs', 0))}")
    if source_url:
        lines.append(f"Source: {source_url}")
    lines.append(f"Score: {info.get('score', 0):.2f}  ({', '.join(info.get('why') or [])})")
    lines.append(f"Layout: {info.get('layout')}  |  {info.get('w')}x{info.get('h')} @ {info.get('fps'):g} fps")
    return "\n".join(lines) + "\n"


def deliver(info, cfg, source_url=""):
    video = Path(info["path"])
    meta = describe(info, cfg, source_url)
    txt = video.with_suffix(".txt")
    txt.write_text(meta, encoding="utf-8")
    files = [video, txt] + ([Path(info["thumb"])] if info.get("thumb") else [])
    _release_upload(files)
    _telegram(video, meta)
    _discord(video, meta)
    log(f"ready: {video.name} ({video.stat().st_size / 1e6:.1f} MB)")


def deliver_file(path, caption):
    """Deliver an arbitrary helper file (preview png, report) the same way."""
    p = Path(path)
    _release_upload([p])
    return p


def _release_upload(files):
    global _release_ready
    if not gh_ready():
        return
    try:
        if not _release_ready:
            subprocess.run(["gh", "release", "create", RELEASE_TAG, "--title",
                            f"Clips (run {os.getenv('GITHUB_RUN_ID', '')})", "--notes", "Edited clips from Stream Clipper"],
                           capture_output=True, text=True)
            _release_ready = True
        r = subprocess.run(["gh", "release", "upload", RELEASE_TAG] + [str(f) for f in files] + ["--clobber"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            warn("release upload failed:", r.stderr[-200:])
    except Exception as e:
        warn("release upload error:", str(e)[:150])


def _telegram(video, meta):
    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        return
    try:
        import requests
        if video.stat().st_size < 49 * 1024 * 1024:
            with open(video, "rb") as f:
                requests.post(f"https://api.telegram.org/bot{tok}/sendVideo",
                              data={"chat_id": chat, "caption": meta[:900], "supports_streaming": "true"},
                              files={"video": f}, timeout=300)
        else:
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": f"{video.name} is larger than 50 MB - get it from the run's Release.\n\n{meta[:800]}"},
                          timeout=60)
    except Exception as e:
        warn("telegram error:", _scrub(e, tok, chat))


def _discord(video, meta):
    hook = os.getenv("DISCORD_WEBHOOK_URL")
    if not hook:
        return
    try:
        import requests
        if video.stat().st_size < 24 * 1024 * 1024:
            with open(video, "rb") as f:
                requests.post(hook, data={"content": meta[:1800]}, files={"file": (video.name, f)}, timeout=300)
        else:
            requests.post(hook, json={"content": f"{video.name} is too large for Discord.\n{meta[:1700]}"}, timeout=60)
    except Exception as e:
        warn("discord error:", _scrub(e, hook))


def write_manifest(out_dir, infos):
    out = Path(out_dir)
    if not infos:
        return
    rows = []
    for i in infos:
        rows.append({"file": Path(i["path"]).name, "rank": i.get("rank"), "score": round(i.get("score", 0), 3),
                     "start": sec_to_hms(i.get("start_abs", 0)), "end": sec_to_hms(i.get("end_abs", 0)),
                     "duration": round(i.get("dur", 0), 1), "layout": i.get("layout"), "hook": i.get("hook"),
                     "title": i.get("title"), "tags": " ".join(i.get("tags") or []), "why": "; ".join(i.get("why") or [])})
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "manifest.json").write_text(dumps(infos, indent=1), encoding="utf-8")
