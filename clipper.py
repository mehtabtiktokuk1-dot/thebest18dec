#!/usr/bin/env python3
"""Stream Clipper v3 - turns live streams and videos into finished vertical clips.

    python clipper.py --url "https://www.youtube.com/watch?v=..." --niche gaming
    python clipper.py --mode selftest          # check the install without any link
    python clipper.py --help                   # every option

Implementation lives in the `streamclip` package next to this file.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from streamclip.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
