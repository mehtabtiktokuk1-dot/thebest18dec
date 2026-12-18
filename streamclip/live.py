"""Live mode: record the stream in segments while processing finished segments in parallel.

Differences to a plain 'cut every N minutes' recorder:
  * each segment is analysed together with the tail of the previous one (`live_overlap`), so a moment that
    straddles a segment boundary is not lost;
  * a registry of already clipped wall-clock ranges prevents the same moment from being clipped twice;
  * chat is collected with wall-clock stamps and re-based per segment (lag-corrected like VOD chat).
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .chat import ChatMsg, LiveChat
from .media import local_source, platform_of, probe, ytdlp
from .pipeline import Engine
from .util import log, warn

MIN_LIVE_SCORE = 0.30

# inputs the GitHub workflow understands (kept in sync with .github/workflows/clipper.yml)
WORKFLOW_INPUTS = ["url", "mode", "niche", "style", "num_clips", "clip_len", "layout", "facecam", "cam_size",
                   "game_fit", "captions", "caption_style", "hook", "prompt", "language", "whisper_model", "quality",
                   "resolution", "segment_minutes", "live_max_minutes", "auto_continue", "chain_index", "extra"]


class Recorder(threading.Thread):
    def __init__(self, cfg, plat, segdir, deadline):
        super().__init__(daemon=True)
        self.cfg, self.plat, self.segdir, self.deadline = cfg, plat, Path(segdir), deadline
        self.seg_sec = int(float(cfg.segment_minutes) * 60)
        self.active = {}
        self.finished = False
        self.reason = "unknown"
        self.proc = []
        self.stop_flag = False

    def _cmds(self, prefix, method):
        out = ["-c", "copy", "-f", "segment", "-segment_time", str(self.seg_sec), "-segment_format", "mpegts",
               "-reset_timestamps", "1", str(self.segdir / f"{prefix}_%05d.ts")]
        base = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin"]
        if method == "streamlink":
            sl = ["streamlink", "--stdout", self.cfg.url, "best"]
            if os.getenv("PROXY_URL"):
                sl[1:1] = ["--http-proxy", os.environ["PROXY_URL"]]
            return sl, base + ["-i", "pipe:0", "-map", "0:v:0", "-map", "0:a:0?"] + out
        r = ytdlp(["-g", "-f", "b[height<=1080]/bv*[height<=1080]+ba/b", self.cfg.url], self.plat)
        urls = [u for u in r.stdout.split() if u.startswith("http")]
        rc = ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "10"]
        if len(urls) >= 2:
            return None, base + rc + ["-i", urls[0]] + rc + ["-i", urls[1], "-map", "0:v:0", "-map", "1:a:0"] + out
        return None, base + rc + ["-i", urls[0], "-map", "0:v:0", "-map", "0:a:0?"] + out

    def run(self):
        methods = ["streamlink", "ytdlp"] if self.plat in ("twitch", "kick") and shutil.which("streamlink") else ["ytdlp"]
        attempt, fails, got_data, midx = 0, 0, False, 0
        while time.time() < self.deadline and not self.stop_flag:
            prefix = f"s{attempt:03d}"
            t0 = time.time()
            self.active[prefix] = True
            try:
                p1cmd, p2cmd = self._cmds(prefix, methods[midx % len(methods)])
                log(f"recording session {attempt} via {methods[midx % len(methods)]}")
                p1 = subprocess.Popen(p1cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) if p1cmd else None
                p2 = subprocess.Popen(p2cmd, stdin=p1.stdout if p1 else None)
                self.proc = [p for p in (p1, p2) if p]
                while p2.poll() is None:
                    if time.time() >= self.deadline or self.stop_flag:
                        p2.send_signal(signal.SIGINT)
                        try:
                            p2.wait(15)
                        except Exception:
                            p2.kill()
                        break
                    time.sleep(1)
                if p1 and p1.poll() is None:
                    p1.terminate()
            except Exception as e:
                log("recorder error:", str(e)[-300:])
            self.active[prefix] = False
            got_data = got_data or any(self.segdir.glob(f"{prefix}_*.ts"))
            if time.time() >= self.deadline:
                self.reason = "time_limit"
                break
            fails = fails + 1 if time.time() - t0 < 90 else 0
            if fails >= 3 and got_data:
                self.reason = "stream_ended"
                break
            if fails >= 20:
                self.reason = "never_live"
                break
            if fails and fails % 2 == 0:
                midx += 1
            attempt += 1
            time.sleep(30 if not got_data else 10)
        if self.reason == "unknown" and time.time() >= self.deadline:
            self.reason = "time_limit"
        self.finished = True

    def completed(self):
        done = []
        for prefix in sorted(self.active):
            files = sorted(self.segdir.glob(f"{prefix}_*.ts"))
            if not files:
                continue
            done += files if not self.active[prefix] else files[:-1]
        return done


class Registry:
    """Wall-clock ranges that already became clips."""

    def __init__(self):
        self.ranges = []
        self.lock = threading.Lock()

    def overlaps(self, a, b):
        with self.lock:
            for (x, y) in self.ranges:
                ov = min(b, y) - max(a, x)
                if ov > 0.3 * min(b - a, y - x):
                    return True
        return False

    def add(self, a, b):
        with self.lock:
            self.ranges.append((a, b))


def _tail(p, seconds, dst):
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-sseof", f"-{seconds}", "-i", str(p), "-c", "copy",
                        "-f", "mpegts", str(dst)], capture_output=True)
    return Path(dst) if r.returncode == 0 and Path(dst).exists() and Path(dst).stat().st_size > 1000 else None


def run_live(cfg, work):
    plat = platform_of(cfg.url)
    work = Path(work)
    segdir = work / "segments"
    segdir.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + float(cfg.live_max_minutes) * 60
    eng = Engine(cfg, work)
    chat = LiveChat()
    if cfg.chat and plat in ("youtube", "twitch"):
        chat.start(cfg.url)
    rec = Recorder(cfg, plat, segdir, deadline)
    rec.start()
    registry = Registry()
    ex = ThreadPoolExecutor(max_workers=1)                       # one segment is processed at a time (CPU bound)
    submitted, futs = set(), []
    state = {"tail": None}
    min_score = cfg.min_score or MIN_LIVE_SCORE

    def job(p):
        tail = state["tail"]
        try:
            dur = probe(p)["dur"]
            if dur < 25:
                log(f"skip tiny segment {p.name}")
                return
            end_wall = p.stat().st_mtime
            start_wall = end_wall - dur
            joined, lead = p, 0.0
            if tail is not None and float(cfg.live_overlap) > 0:
                joined = work / f"{p.stem}_join.ts"
                with open(joined, "wb") as out:
                    for part in (tail, p):
                        with open(part, "rb") as f:
                            shutil.copyfileobj(f, out, 1 << 20)
                lead = probe(tail)["dur"]
            jstart = start_wall - lead
            jdur = lead + dur
            rel = [ChatMsg(m.t - jstart, m.user, m.text) for m in chat.between(jstart, end_wall)]
            src = local_source(joined)
            an = eng.analyse(src, 0.0, jdur, msgs=rel, label=p.stem, min_score=min_score, key=p.stem)
            fresh = [c for c in an.chosen if not registry.overlaps(jstart + c["start"], jstart + c["end"])]
            if len(fresh) < len(an.chosen):
                log(f"[{p.stem}] {len(an.chosen) - len(fresh)} moment(s) already clipped from the previous segment")
            res = eng.render_moments(lambda s, e: [local_source(joined)], fresh, 0.0, p.stem, an.sig,
                                     url_key=cfg.url)
            for c in fresh:
                registry.add(jstart + c["start"], jstart + c["end"])
            if float(cfg.live_overlap) > 0:
                newtail = _tail(p, float(cfg.live_overlap), work / f"tail_{p.stem}.ts")
                old, state["tail"] = state["tail"], newtail
                if old:
                    Path(old).unlink(missing_ok=True)
            if joined != p:
                Path(joined).unlink(missing_ok=True)
        except Exception as e:
            warn(f"segment {p.name} failed: {str(e)[:300]}")
        finally:
            p.unlink(missing_ok=True)

    chained = False
    while True:
        for p in rec.completed():
            if p not in submitted:
                submitted.add(p)
                log(f"segment ready: {p.name} -> processing (recording continues)")
                futs.append(ex.submit(job, p))
        if rec.finished and all(p in submitted for p in rec.completed()):
            break
        if (not chained and cfg.auto_continue and time.time() > deadline - 180 and not rec.finished
                and int(cfg.chain_index) < 8):
            chained = True
            dispatch_next(cfg)
        time.sleep(3)
    ex.shutdown(wait=True)
    log(f"live finished: {rec.reason}")
    from . import deliver as dl
    dl.write_manifest(eng.out, eng.delivered)
    if rec.reason == "never_live":
        raise RuntimeError("The stream never went live (or the link is wrong / blocked).")
    return eng.delivered


def dispatch_next(cfg):
    """Start a follow-up workflow run when this one is about to hit the 6 h GitHub limit."""
    if not (shutil.which("gh") and os.getenv("GH_TOKEN")):
        log("cannot auto-continue (gh / token missing)")
        return
    wf = os.path.basename((os.getenv("GITHUB_WORKFLOW_REF", "") or "clipper.yml@").split("@")[0]) or "clipper.yml"
    vals = {"url": cfg.url, "mode": "live", "niche": cfg.niche, "style": cfg.style, "num_clips": cfg.num_clips,
            "clip_len": cfg.clip_len, "layout": cfg.layout, "facecam": cfg.facecam, "cam_size": cfg.cam_size,
            "game_fit": cfg.game_fit, "captions": str(cfg.captions).lower(), "caption_style": cfg.caption_style,
            "hook": str(cfg.hook).lower(), "prompt": cfg.prompt, "language": cfg.language,
            "whisper_model": cfg.whisper_model, "quality": cfg.quality, "resolution": cfg.resolution,
            "segment_minutes": cfg.segment_minutes, "live_max_minutes": cfg.live_max_minutes,
            "auto_continue": "true", "chain_index": int(cfg.chain_index) + 1, "extra": os.getenv("IN_EXTRA", "")}
    args = ["gh", "workflow", "run", wf]
    for k in WORKFLOW_INPUTS:
        if k in vals and str(vals[k]) != "":
            args += ["-f", f"{k}={vals[k]}"]
    r = subprocess.run(args, capture_output=True, text=True)
    log("continuation run started" if r.returncode == 0 else "continuation failed: " + r.stderr[-300:])
