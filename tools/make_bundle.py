#!/usr/bin/env python3
"""Build the single-file edition of Stream Clipper.

    python tools/make_bundle.py                 ->  dist/clipper.py

The result is ONE file (~1.3 MB) that contains the whole program, the fonts and the face model.  On first run it unpacks
itself to a hidden folder next to it (.clipper_runtime/) and then behaves exactly like the multi-file version.  It exists
for people who can only upload single files to GitHub (phone browser): upload dist/clipper.py as `clipper.py`,
`requirements.txt` and `.github/workflows/clipper.yml`, and you are done.
"""
import argparse
import base64
import hashlib
import io
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INCLUDE = [("streamclip", "*.py"), ("assets/fonts", "*"), ("assets/test", "*"), ("models", "*")]

TEMPLATE = '''#!/usr/bin/env python3
"""Stream Clipper v{version} - single-file edition (self-unpacking).

    python clipper.py --url "https://www.youtube.com/watch?v=..." --niche gaming
    python clipper.py --mode selftest          # check the install without any link
    python clipper.py --help                   # every option

On first run this file unpacks the program to ./.clipper_runtime/ (set CLIPPER_HOME to change that) and runs it.
Source of truth: the multi-file project; rebuild with  python tools/make_bundle.py
"""
import base64
import io
import os
import sys
import zipfile
from pathlib import Path

DIGEST = "{digest}"
PAYLOAD = (
{payload}
)


def _unpack():
    home = Path(os.environ.get("CLIPPER_HOME") or Path(__file__).resolve().parent / ".clipper_runtime")
    stamp = home / ".digest"
    try:
        if stamp.read_text() == DIGEST and (home / "streamclip" / "cli.py").exists():
            return home
    except OSError:
        pass
    home.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode("".join(PAYLOAD)))) as z:
        for info in z.infolist():
            target = (home / info.filename).resolve()
            if home.resolve() not in target.parents:               # never write outside the runtime folder
                raise SystemExit("corrupt bundle")
            z.extract(info, home)
    stamp.write_text(DIGEST)
    return home


if __name__ == "__main__":
    sys.path.insert(0, str(_unpack()))
    from streamclip.cli import main
    sys.exit(main())
'''


def build(out: Path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for folder, pattern in INCLUDE:
            for p in sorted((ROOT / folder).glob(pattern)):
                if p.is_file() and "__pycache__" not in p.parts:
                    z.write(p, p.relative_to(ROOT).as_posix())
    data = buf.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:16]
    b64 = base64.b64encode(data).decode("ascii")
    lines = textwrap.wrap(b64, 100)
    payload = "\n".join(f'    "{ln}"' for ln in lines)
    version = "?"
    for ln in (ROOT / "streamclip" / "__init__.py").read_text().splitlines():
        if ln.startswith("__version__"):
            version = ln.split("=")[1].strip().strip("\"'")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEMPLATE.format(version=version, digest=digest, payload=payload), encoding="utf-8")
    return out, len(data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=str(ROOT / "dist" / "clipper.py"))
    a = ap.parse_args()
    path, n = build(Path(a.out))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB, payload {n / 1e6:.2f} MB zipped)")
