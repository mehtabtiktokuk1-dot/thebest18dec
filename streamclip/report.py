"""Single-file HTML report: hype timeline (with the picked moments), per-signal curves and a table of clips with
the reasons they were chosen.  No external assets, opens from a phone."""
from __future__ import annotations

import base64
import html
from pathlib import Path

import numpy as np

from .util import sec_to_hms

COLORS = {"fused": "#ffd400", "audio": "#4cc9f0", "chat": "#f72585", "heat": "#80ed99", "text": "#b388ff",
          "visual": "#ff9f1c", "laugh": "#2ec4b6"}


def _pool(v, m=1200):
    v = np.asarray(v, dtype=np.float64)
    if len(v) <= m:
        return v
    k = int(np.ceil(len(v) / m))
    pad = (-len(v)) % k
    return np.pad(v, (0, pad), constant_values=0).reshape(-1, k).max(1)


def _path(v, w, h, pad=6):
    v = _pool(v)
    n = len(v)
    if n < 2:
        return ""
    xs = np.linspace(pad, w - pad, n)
    ys = h - pad - np.clip(v, 0, 1) * (h - 2 * pad)
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def _thumb(p):
    try:
        if p and Path(p).exists():
            return "data:image/jpeg;base64," + base64.b64encode(Path(p).read_bytes()).decode()
    except Exception:
        pass
    return ""


def write_html_report(path, cfg, an, results, t0):
    sig = an.sig
    W, H = 1000, 220
    n = max(1, sig.n)
    lines = []
    for k in ("audio", "chat", "heat", "text", "visual"):
        if k in sig.parts:
            lines.append(f'<path d="{_path(sig.parts[k], W, H)}" stroke="{COLORS[k]}" fill="none" stroke-width="1" opacity=".55"/>')
    lines.append(f'<path d="{_path(sig.fused, W, H)}" stroke="{COLORS["fused"]}" fill="none" stroke-width="2"/>')
    marks = []
    for i, c in enumerate(sorted(an.chosen, key=lambda c: -c["final"]), 1):
        x0, x1 = 6 + c["start"] / n * (W - 12), 6 + c["end"] / n * (W - 12)
        marks.append(f'<rect x="{x0:.1f}" y="4" width="{max(2, x1 - x0):.1f}" height="{H - 8}" fill="#ffd400" opacity=".14"/>'
                     f'<text x="{(x0 + x1) / 2:.1f}" y="18" fill="#ffd400" font-size="14" text-anchor="middle">#{i}</text>')
    legend = " ".join(f'<span style="color:{COLORS[k]}">&#9632; {k}</span>' for k in ["fused"] + [k for k in COLORS if k in sig.parts and k not in ("fused", "laugh")])
    by_name = {Path(r["path"]).name: r for r in results}
    rows = []
    for i, c in enumerate(sorted(an.chosen, key=lambda c: -c["final"]), 1):
        res = next((r for r in results if r.get("rank") == i), None)
        thumb = _thumb(res.get("thumb")) if res else ""
        img = f'<img src="{thumb}" height="120">' if thumb else ""
        rows.append(
            f"<tr><td>{i}</td><td>{img}</td><td><b>{html.escape(c.get('hook', ''))}</b><br>{html.escape(c.get('title', ''))}"
            f"<br><small>{html.escape(' '.join(c.get('tags') or []))}</small></td>"
            f"<td>{sec_to_hms(t0 + c['start'])}<br>{c['dur']:.0f}s</td><td>{c['final']:.2f}</td>"
            f"<td>{html.escape('; '.join(c.get('why') or []))}</td>"
            f"<td>{html.escape(res['layout']) if res else '-'}</td></tr>")
    notes = "".join(f"<li>{html.escape(x)}</li>" for x in an.notes)
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stream Clipper report</title><style>
body{{font:15px system-ui,sans-serif;background:#101114;color:#e8e8ea;margin:0;padding:16px;max-width:1100px}}
h1{{font-size:20px}} svg{{width:100%;height:auto;background:#17181d;border-radius:8px}}
table{{border-collapse:collapse;width:100%;margin-top:14px}} td,th{{border-bottom:1px solid #2a2c33;padding:8px;vertical-align:top;text-align:left}}
small{{color:#9aa}} img{{border-radius:6px}} .leg{{font-size:13px;margin:8px 0}}
@media (prefers-color-scheme: light){{body{{background:#fff;color:#111}}svg{{background:#f4f4f6}}td,th{{border-color:#ddd}}}}
</style></head><body>
<h1>Stream Clipper report</h1>
<div>{html.escape(cfg.url or '')} &middot; niche {cfg.niche} &middot; range {sec_to_hms(t0)} + {an.dur / 60:.0f} min</div>
<div class="leg">{legend}</div>
<svg viewBox="0 0 {W} {H}">{''.join(lines)}{''.join(marks)}</svg>
<ul>{notes}</ul>
<table><tr><th>#</th><th></th><th>Hook / title</th><th>Time</th><th>Score</th><th>Why</th><th>Layout</th></tr>{''.join(rows)}</table>
</body></html>"""
    Path(path).write_text(doc, encoding="utf-8")
