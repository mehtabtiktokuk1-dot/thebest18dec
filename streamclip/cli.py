"""Command line entry: `python clipper.py --url ... [options]` (or IN_* environment variables inside GitHub Actions)."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

from . import __version__
from .config import build_config
from .media import get_info, platform_of, require_tools
from .util import log, warn


def _detect_live(cfg):
    if os.path.exists(cfg.url):
        return False
    info = get_info(cfg.url, platform_of(cfg.url))
    if info is None:
        raise RuntimeError("Could not read this link (blocked, private or wrong). For YouTube bot blocks see the README "
                           "section 'YouTube blocks bots'.")
    return bool(info.get("is_live"))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("--version", "-V"):
        print(f"Stream Clipper {__version__}")
        return 0
    cfg = build_config(argv, os.environ)
    require_tools()
    work = Path(cfg.work)
    work.mkdir(parents=True, exist_ok=True)
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    log(f"Stream Clipper {__version__} - mode={cfg.mode} niche={cfg.niche} style={cfg.style}")
    if cfg.debug:
        log("config:", {k: getattr(cfg, k) for k in sorted(vars(cfg)) if not k.startswith("_")})
    try:
        return _dispatch(cfg, work)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        if cfg.debug:
            traceback.print_exc()
        print(f"\nERROR: {e}", file=sys.stderr)
        return 1


def _dispatch(cfg, work):
    mode = cfg.mode
    if mode == "doctor":
        from .selftest import doctor
        return 1 if doctor(cfg, work) else 0
    if mode == "selftest":
        from .selftest import selftest
        return 1 if selftest(cfg, work) else 0
    if mode in ("auto", "vod", "live", "analyze", "preview") and not cfg.url:
        raise RuntimeError("No link given. Use --url <link or file>, or mode=selftest / doctor.")
    if mode == "rerender":
        from .pipeline import run_rerender
        run_rerender(cfg, work)
        return 0
    if mode == "preview":
        from .pipeline import run_preview
        run_preview(cfg, work)
        return 0
    if mode == "auto":
        mode = "live" if _detect_live(cfg) else "vod"
        log(f"detected: {'LIVE stream' if mode == 'live' else 'recorded video'}")
    if mode == "live":
        from .live import run_live
        run_live(cfg, work)
        return 0
    from . import deliver as dl
    from .pipeline import run_vod
    run_vod(cfg, work, analyze_only=(mode == "analyze"))
    return 0
