"""ASS caption + hook + watermark + progress-bar builder (rendered by ffmpeg's libass `ass` filter).

Design notes
------------
* The ASS canvas is ALWAYS 1080x1920; libass scales it to the real frame (1440x2560 etc.), so every pixel value
  in this file is "1080-wide" pixels.
* Safe zones: platform UI (TikTok / Reels / Shorts) covers roughly the top 15 %, the bottom 25-35 % and a ~12 %
  right-hand button rail.  Captions therefore sit on a centre line at ~63 % of the height (y ~ 1210), never lower
  than y = 1390, with >= 90 px side margins.  The hook banner sits at ~17 % of the height.
* Caption styles
    pop      Archivo Black, UPPERCASE, white + thick outline, active word in accent colour with a 135 % -> 100 % pop
    bold     Poppins Bold, sentence case, active word accent, gentle pop
    karaoke  Inter ExtraBold, whole line at once, colour sweeps white -> accent as it is spoken (\\kf)
    minimal  Poppins Bold, sentence case, thin outline, line fades in/out
    neon     Anton, white with a coloured glow (two layers: blurred glow + crisp text)
    box      Poppins Bold on a dark box; emphasised words get an accent-coloured box
* Word-by-word styles (pop / bold / neon / box) show the whole group and highlight the active word, emitting one
  event per word.  Events never overlap on one layer and are at least 0.12 s long.
"""
from __future__ import annotations

import os
import re
import unicodedata

from .util import FONTS_DIR, clamp

CANVAS_W, CANVAS_H = 1080, 1920
MAX_TEXT_W = 900                    # 1080 - 2 * 90 px side margin
MAX_CENTER_Y = 1390                 # hard floor for caption centre line (bottom UI zone starts ~1250-1440)
MIN_EVENT = 0.12
TAIL = 0.35                         # a group may linger this long after its last word

# Layers (higher = on top)
L_BAR, L_HANDLE, L_GLOW, L_CAP, L_HOOK = 1, 2, 3, 4, 6

SENT_END = (".", "?", "!", "…", "。", "！", "？", "؟", "।")
CLAUSE_END = (",", ";", ":", "，", "、", "،")
_STRIP = ".,;:…。،।"            # punctuation removed in word-by-word styles (keeps ? and !)
_CORE_STRIP = ".,;:!?…\"'“”‘’()[]{}-–—*"

# --------------------------------------------------------------------------- style table
# em = average glyph advance per character (incl. spaces) in em units, measured on the bundled fonts.
CAPTION_STYLES = {
    "pop": dict(mode="word", font="Archivo Black", bold=0, size=88, em=0.67, upper=True, max_words=3, max_chars=18,
                outline=10, shadow=3, color="FFFFFF", accent="FFE600", emph="FF3B30", pop=1.35, pop_ms=120,
                y=0.63, strip_punct=True, hook_box="FFE600"),
    "bold": dict(mode="word", font="Poppins", bold=-1, size=82, em=0.57, upper=False, max_words=3, max_chars=22,
                 outline=8, shadow=2, color="FFFFFF", accent="FFE600", emph="FF3B30", pop=1.18, pop_ms=100,
                 y=0.63, strip_punct=True, hook_box="FFFFFF"),
    "karaoke": dict(mode="karaoke", font="Inter ExtraBold", bold=0, size=70, em=0.50, upper=False, max_words=5,
                    max_chars=34, outline=7, shadow=2, color="FFFFFF", accent="FFE600", emph="FF3B30", pop=1.0,
                    pop_ms=0, y=0.63, strip_punct=False, two_line=True, hook_box="FFFFFF"),
    "minimal": dict(mode="line", font="Poppins", bold=-1, size=60, em=0.52, upper=False, max_words=5, max_chars=34,
                    outline=4, shadow=2, color="FFFFFF", accent="FFFFFF", emph="FFE600", pop=1.0, pop_ms=0,
                    y=0.65, strip_punct=False, two_line=True, fade_ms=140, hook_box="FFFFFF"),
    "neon": dict(mode="word", font="Anton", bold=0, size=104, em=0.41, upper=True, max_words=3, max_chars=20,
                 outline=4, shadow=0, color="FFFFFF", accent="00E5FF", emph="FF2E93", pop=1.22, pop_ms=110,
                 y=0.63, strip_punct=True, glow=True, hook_box="00E5FF"),
    "box": dict(mode="word", font="Poppins", bold=-1, size=76, em=0.57, upper=False, max_words=3, max_chars=22,
                outline=15, shadow=0, color="FFFFFF", accent="FFE600", emph="FFE600", pop=1.12, pop_ms=100,
                y=0.63, strip_punct=True, box=True, hook_box="FFE600"),
}

_STYLE_BY_PRESET = {"hype": "pop", "clean": "bold", "podcast": "karaoke", "cinematic": "minimal", "minimal": "minimal"}


def resolve_caption_style(cfg) -> str:
    """cfg.caption_style, with 'auto' resolved from the editing preset (cfg.style)."""
    name = str(getattr(cfg, "caption_style", "auto") or "auto").lower()
    if name in CAPTION_STYLES:
        return name
    return _STYLE_BY_PRESET.get(str(getattr(cfg, "style", "") or "").lower(), "bold")


# --------------------------------------------------------------------------- small helpers
def _bgr(hex_rgb: str) -> str:
    h = (hex_rgb or "FFFFFF").strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        h = "FFFFFF"
    return (h[4:6] + h[2:4] + h[0:2]).upper()


def _c(hex_rgb: str) -> str:
    """Inline override colour, e.g. {\\1c&H00E6FF&}."""
    return f"&H{_bgr(hex_rgb)}&"


def _sc(hex_rgb: str, alpha: int = 0) -> str:
    """Style-table colour with alpha byte (00 opaque ... FF transparent)."""
    return f"&H{int(alpha):02X}{_bgr(hex_rgb)}"


def _cs(t: float) -> str:
    cs = int(round(max(0.0, t) * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _esc(s: str) -> str:
    """Make arbitrary text safe for an ASS Text field (no override blocks, no escapes, one line)."""
    s = re.sub(r"[{}\\]", " ", str(s))
    return re.sub(r"[\r\n\t]+", " ", s).strip()


def _upper_ok(text: str) -> bool:
    """Only Latin / Cyrillic / Greek text is upper-cased; Arabic, Indic, CJK etc. are left untouched."""
    for ch in text:
        if ch.isalpha() and not unicodedata.name(ch, "").startswith(("LATIN", "CYRILLIC", "GREEK")):
            return False
    return True


BOX_COLOR = "0E1116"                                      # plain caption box of the "box" style (opaque: translucent boxes
                                                          # of neighbouring words overlap and show dark seams)


def _is_rtl(text: str) -> bool:
    """True when most letters are Arabic-script / Hebrew (Urdu, Arabic, Persian, Hebrew ...)."""
    rtl = tot = 0
    for ch in text:
        if ch.isalpha():
            tot += 1
            o = ord(ch)
            if 0x0590 <= o <= 0x08FF or 0xFB1D <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF:
                rtl += 1
    return tot > 0 and rtl * 2 > tot


def _emit_order(n: int, brk, rtl: bool):
    """Order in which the words of a group are written into an ASS line.

    libass lays out override-tag separated segments left to right even for right-to-left scripts (each word is shaped
    correctly, but the sequence is not mirrored), so RTL groups are written in reverse: the first spoken word ends up on
    the right.  With a two-line break each line is reversed on its own."""
    idx = list(range(n))
    if not rtl:
        return idx
    if brk is None or not 0 < brk < n:
        return idx[::-1]
    return idx[:brk][::-1] + idx[brk:][::-1]


def _run_break(k: int, rtl: bool) -> float:
    """libass shapes and bidi-orders each run of identical styling on its own and puts separate runs side by side
    left to right.  For RTL text every word must therefore be its own run (reversed order, see _emit_order), but two
    neighbours with identical tags would be merged back into one run, which flips their mutual order.  A 0.5 % width
    difference on every second word (invisible) keeps all words apart."""
    return 0.5 if rtl and k % 2 else 0.0


def _char_em(ch: str, base: float) -> float:
    o = ord(ch)
    if ch == " ":
        return 0.25
    if 0x2E80 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF or 0x3040 <= o <= 0x30FF or 0xFF00 <= o <= 0xFFEF:
        return 1.0                                      # CJK / full-width
    if o < 0x250 or 0x370 <= o <= 0x52F:
        return base                                     # Latin, Greek, Cyrillic
    return 0.62                                         # Arabic, Indic, ...


def _units(text: str, base_em: float) -> float:
    return sum(_char_em(ch, base_em) for ch in text)


def _core(token: str) -> str:
    return str(token).strip(_CORE_STRIP).lower()


# --------------------------------------------------------------------------- grouping
def group_words(words, max_words=3, max_chars=22, gap=0.55):
    """Split a word list into on-screen groups.

    A new group starts at sentence punctuation, after a comma once the line has >= 2 words, after a pause longer
    than `gap`, and whenever max_words / max_chars would be exceeded.  Words are never split.
    """
    groups, cur, chars = [], [], 0
    for w in words:
        t = str(w.get("w", "")).strip()
        if not t:
            continue
        if cur:
            prev = cur[-1]["w"].strip().rstrip("\"'”’)]")
            brk = (len(cur) >= max_words
                   or chars + 1 + len(t) > max_chars
                   or w["s"] - cur[-1]["e"] > gap
                   or prev.endswith(SENT_END)
                   or (prev.endswith(CLAUSE_END) and len(cur) >= 2))
            if brk:
                groups.append(cur)
                cur, chars = [], 0
        chars += len(t) + (1 if cur else 0)
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


def _prep_words(words, dur):
    out = []
    for w in words or []:
        t = str(w.get("w", "")).strip()
        if not t:
            continue
        try:
            s, e = float(w["s"]), float(w.get("e", w["s"] + 0.3))
        except (KeyError, TypeError, ValueError):
            continue
        if s >= dur or e < 0:
            continue
        s = max(0.0, s)
        e = min(max(e, s + 0.04), dur)
        out.append({"w": t, "s": s, "e": e, "emph": bool(w.get("emph"))})
    out.sort(key=lambda x: x["s"])
    return out


# --------------------------------------------------------------------------- emphasis
def _mark_emphasis(groups, cfg, emphasis_words, per_group_cap):
    """-> list (per group) of sets of emphasised word indexes."""
    if not getattr(cfg, "emphasize", True):
        return [set() for _ in groups]
    extra = {_core(w) for w in (emphasis_words or []) if w}
    flat = [w["w"].strip(_CORE_STRIP) for g in groups for w in g]
    caps_share = (sum(1 for t in flat if t.isalpha() and t.isupper()) / max(1, len(flat))) if flat else 0
    result = []
    for g in groups:
        explicit, heur = [], []
        for i, w in enumerate(g):
            raw = w["w"].strip()
            core = raw.strip(_CORE_STRIP)
            if w.get("emph") or _core(raw) in extra:
                explicit.append((len(core), i))
                continue
            score = 0
            if any(ch.isdigit() for ch in core):
                score = 3
            elif core.isalpha() and core.isupper() and len(core) >= 3 and caps_share < 0.6 and _upper_ok(core):
                score = 2
            elif raw.endswith("!") and len(core) >= 3:
                score = 1
            if score:
                heur.append((score * 100 + len(core), i))
        pick = sorted(explicit, reverse=True)[:per_group_cap]
        if not pick:
            pick = sorted(heur, reverse=True)[:1]
        result.append({i for _, i in pick})
    return result


# --------------------------------------------------------------------------- layout maths
def _fit_size(units_em: float, size: float, max_w: float = MAX_TEXT_W, floor: float = 0.55) -> float:
    est = units_em * size * 1.05
    if est <= max_w:
        return size
    return max(size * floor, size * max_w / est)


def _split_two_lines(widths, spaces_w):
    """Best split index k (words[:k] / words[k:]) minimising the longer line. widths = per-word units."""
    best, best_k = None, 1
    for k in range(1, len(widths)):
        a = sum(widths[:k]) + spaces_w * (k - 1)
        b = sum(widths[k:]) + spaces_w * (len(widths) - k - 1)
        m = max(a, b)
        if best is None or m < best:
            best, best_k = m, k
    return best_k


def _positions(cfg, st, layout_info):
    x, y = CANVAS_W // 2, st["y"] * CANVAS_H
    li = layout_info or {}
    if li.get("caption_y"):
        y = float(li["caption_y"])
    if li.get("caption_x"):
        x = float(li["caption_x"])
    cy = float(getattr(cfg, "caption_y", 0) or 0)
    if cy > 0:
        y = cy * CANVAS_H if cy <= 1.5 else cy
    return int(clamp(x, 270, 810)), int(clamp(y, 0.28 * CANVAS_H, MAX_CENTER_Y))


# --------------------------------------------------------------------------- ass fragments
def _style_line(name, font, size, primary, secondary, outline, back, bold, border, outline_w, shadow, align=5):
    return (f"Style: {name},{font},{int(round(size))},{primary},{secondary},{outline},{back},{bold},0,0,0,100,100,0,0,"
            f"{border},{outline_w},{shadow},{align},0,0,0,1")


def _word_text(disp, active, emph, st, colors, size, glow=False):
    """Text of one word-mode event: whole group, `active` highlighted (pop-in), emphasised words coloured."""
    parts = []
    rtl = _is_rtl(" ".join(disp))
    order = _emit_order(len(disp), None, rtl)
    last = order[-1]
    for k, j in enumerate(order):
        txt = disp[j]
        dx = _run_break(k, rtl)
        is_act, is_emph = j == active, j in emph
        base = 115 if is_emph else 100
        if glow:                                          # glow layer: accent-coloured halo behind the text
            col = colors["emph"] if is_emph else colors["accent"]
        elif is_emph:
            col = colors["emph"]
        elif is_act and not st.get("glow"):               # neon keeps crisp text white; the halo carries the colour
            col = colors["accent"]
        else:
            col = colors["text"]
        tags = f"\\1c{_c(col)}"
        if glow and not is_act and not is_emph:           # dim halo for the words that are not being spoken
            tags += "\\1a&H90&\\3a&H90&"
        if st.get("box"):                                 # per-word box colour
            if is_emph:
                tags += f"\\3c{_c(colors['emph'])}\\1c{_c('111111')}"
            else:                                         # override tags persist: always restore the plain box colour
                tags += f"\\3c{_c(BOX_COLOR)}"
        if glow:
            tags += f"\\3c{_c(col)}"
        if is_act and st["pop"] > 1.0:
            start = int(min(150, round(base * st["pop"])))
            tags += (f"\\fscx{start + dx:g}\\fscy{start}\\t(0,{int(st['pop_ms'])},\\fscx{base + dx:g}\\fscy{base})")
        else:
            tags += f"\\fscx{base + dx:g}\\fscy{base}"
        parts.append("{" + tags + "}" + txt + (" " if j != last else ""))
    return "".join(parts)


def _display_tokens(group, st):
    out = []
    for w in group:
        t = _esc(w["w"])
        if st.get("strip_punct"):
            t = t.strip(_STRIP) or t
        if st.get("upper") and _upper_ok(t):
            t = t.upper()
        out.append(t)
    return out


def _schedule_words(groups, dur):
    """-> list of [start, end, gi, wi] for word-mode events (non-overlapping, >= MIN_EVENT)."""
    evs = []
    for gi, g in enumerate(groups):
        nxt = groups[gi + 1][0]["s"] if gi + 1 < len(groups) else None
        for wi, w in enumerate(g):
            if wi + 1 < len(g):
                e = g[wi + 1]["s"]
            else:
                e = w["e"] + TAIL
                if nxt is not None:
                    e = min(e, nxt)
            evs.append([w["s"], e, gi, wi])
    cursor, out = 0.0, []
    for s, e, gi, wi in evs:
        s = max(s, cursor)
        if s >= dur - 0.04:
            continue
        e = min(max(e, s + MIN_EVENT), dur)
        if e - s < 0.04:
            continue
        out.append([s, e, gi, wi])
        cursor = e
    return out


# --------------------------------------------------------------------------- hook / watermark / bar
def _wrap_hook(text: str, width: int = 16, max_lines: int = 3):
    import textwrap
    words = text.split()
    for w_ in range(width, 27, 2):
        lines = textwrap.wrap(" ".join(words), width=w_, break_long_words=False, break_on_hyphens=False) or [text]
        if len(lines) <= max_lines:
            return lines
    lines = lines[:max_lines]
    lines[-1] = lines[-1].rstrip(".,!? ") + "…"
    return lines


def _hook_events(hook, dur, cfg, st, layout_info, accent):
    text = _esc(hook)
    if not text or dur < 1.0:
        return []
    li = layout_info or {}
    y = int(li.get("hook_y") or 0.17 * CANVAS_H)
    style = str(getattr(cfg, "hook_style", "auto") or "auto")
    boxed = style != "text"
    if _upper_ok(text):
        text = text.upper()
    lines = _wrap_hook(text, 16)
    longest = max(len(l) for l in lines)
    base = 66 if boxed else 72
    em = 0.67 if boxed else 0.67
    size = _fit_size(longest * em, base, MAX_TEXT_W - (40 if boxed else 0), floor=0.6)
    secs = clamp(float(getattr(cfg, "hook_secs", 3.0) or 3.0), 0.8, dur)
    body = "\\N".join(lines)
    anim = ("\\fscx72\\fscy72\\fad(120,220)\\t(0,150,\\fscx106\\fscy106)\\t(150,270,\\fscx100\\fscy100)")
    name = "HookBox" if boxed else "HookText"
    tags = f"{{\\an5\\pos({CANVAS_W // 2},{y})\\fs{int(round(size))}{anim}}}"
    return [f"Dialogue: {L_HOOK},{_cs(0.0)},{_cs(secs)},{name},,0,0,0,,{tags}{body}"]


def _handle_events(cfg, dur, cap_y):
    handle = _esc(getattr(cfg, "handle", "") or "")
    if not handle:
        return []
    y = int(clamp(cap_y - 170, 420, 1100))
    return [f"Dialogue: {L_HANDLE},{_cs(0)},{_cs(dur)},Handle,,0,0,0,,{{\\an4\\pos(56,{y})}}{handle}"]


def _bar_events(cfg, dur, accent):
    if str(getattr(cfg, "progress_bar", "off")).lower() not in ("on", "true", "1", "yes"):
        return []
    y0, h = 1906, 10
    shape = f"m 0 0 l {CANVAS_W} 0 {CANVAS_W} {h} 0 {h}"
    track = (f"Dialogue: {L_BAR},{_cs(0)},{_cs(dur)},Bar,,0,0,0,,"
             f"{{\\an7\\pos(0,{y0})\\p1\\bord0\\shad0\\1c&HFFFFFF&\\1a&HC8&}}{shape}{{\\p0}}")
    ms = max(100, int(dur * 1000))
    fill = (f"Dialogue: {L_BAR + 1},{_cs(0)},{_cs(dur)},Bar,,0,0,0,,"
            f"{{\\an7\\pos(0,{y0})\\p1\\bord0\\shad0\\1c{_c(accent)}\\1a&H4D&\\fscx1\\t(0,{ms},\\fscx100)}}{shape}{{\\p0}}")
    return [track, fill]


# --------------------------------------------------------------------------- main entry
def build_ass(words, hook, dur, cfg, layout_info=None, emphasis_words=None, out_w=1080) -> str:
    """Return the full ASS document text.

    words: [{"w","s","e", optional "emph"}] relative to clip start.  hook: headline text or "".
    layout_info: optional {"layout", "caption_y", "hook_y", "caption_x"} in 1080x1920 canvas pixels.
    out_w is accepted for API symmetry; the canvas is always 1080x1920 (libass scales it).
    """
    dur = max(0.2, float(dur))
    name = resolve_caption_style(cfg)
    st = dict(CAPTION_STYLES[name])
    if getattr(cfg, "caption_font", ""):
        st["font"] = str(cfg.caption_font)
    colors = {"text": (getattr(cfg, "caption_color", "") or st["color"]),
              "accent": (getattr(cfg, "accent", "") or st["accent"]),
              "emph": st["emph"]}
    if colors["emph"].upper() == colors["accent"].upper() and not st.get("box"):
        colors["emph"] = "FF3B30"
    scale = float(getattr(cfg, "caption_scale", 1.0) or 1.0)
    base_size = st["size"] * scale
    cap_x, cap_y = _positions(cfg, st, layout_info)
    mw = int(getattr(cfg, "caption_words", 0) or 0)
    max_words = mw if mw > 0 else st["max_words"]
    max_chars = int(st["max_chars"] * max(1.0, max_words / st["max_words"]))

    # ---------------------------------------------------------------- styles
    outline_c, back_c = "000000", "000000"
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {CANVAS_W}", f"PlayResY: {CANVAS_H}",
        "WrapStyle: 2", "ScaledBorderAndShadow: yes", "YCbCr Matrix: None", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
    ]
    if st.get("box"):
        lines.append(_style_line("Cap", st["font"], base_size, _sc(colors["text"]), _sc(colors["text"]),
                                 _sc(BOX_COLOR, 0x00), _sc("000000", 0xFF), st["bold"], 3, st["outline"], 0))
    elif name == "karaoke":
        lines.append(_style_line("Cap", st["font"], base_size, _sc(colors["accent"]), _sc(colors["text"]),
                                 _sc(outline_c), _sc(back_c, 0x60), st["bold"], 1, st["outline"], st["shadow"]))
    elif st.get("glow"):
        lines.append(_style_line("Cap", st["font"], base_size, _sc(colors["text"]), _sc(colors["text"]),
                                 _sc(colors["accent"]), _sc(back_c, 0xFF), st["bold"], 1, st["outline"], 0))
        lines.append(_style_line("CapGlow", st["font"], base_size, _sc(colors["accent"]), _sc(colors["accent"]),
                                 _sc(colors["accent"]), _sc(back_c, 0xFF), st["bold"], 1, 14, 0))
    else:
        lines.append(_style_line("Cap", st["font"], base_size, _sc(colors["text"]), _sc(colors["text"]),
                                 _sc(outline_c), _sc(back_c, 0x70), st["bold"], 1, st["outline"], st["shadow"]))
    hook_box = (getattr(cfg, "accent", "") or st["hook_box"])
    lines.append(_style_line("HookBox", "Archivo Black", 66, _sc("111111"), _sc("111111"), _sc(hook_box), _sc("000000", 0xFF),
                             0, 3, 20, 0))
    lines.append(_style_line("HookText", "Archivo Black", 72, _sc("FFFFFF"), _sc("FFFFFF"), _sc("000000"),
                             _sc("000000", 0x60), 0, 1, 9, 3))
    lines.append(_style_line("Handle", "Poppins", 34, _sc("FFFFFF", 0x66), _sc("FFFFFF", 0x66), _sc("000000", 0x80),
                             _sc("000000", 0xFF), -1, 1, 2, 0, align=4))
    lines.append(_style_line("Bar", "Poppins", 20, _sc("FFFFFF"), _sc("FFFFFF"), _sc("000000"), _sc("000000", 0xFF),
                             0, 1, 0, 0, align=7))
    lines += ["", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]

    # ---------------------------------------------------------------- captions
    ev = []
    clean = _prep_words(words, dur) if getattr(cfg, "captions", True) else []
    if clean:
        groups = group_words(clean, max_words=max_words, max_chars=max_chars)
        emph_sets = _mark_emphasis(groups, cfg, emphasis_words, 2 if st["mode"] != "word" else 1)
        pos = f"\\an5\\pos({cap_x},{cap_y})"
        if st["mode"] == "word":
            disp = [_display_tokens(g, st) for g in groups]
            for s, e, gi, wi in _schedule_words(groups, dur):
                toks = disp[gi]
                em_set = emph_sets[gi]
                units = _units(" ".join(toks), st["em"]) + sum(0.15 * _units(toks[i], st["em"]) for i in em_set)
                size = _fit_size(units, base_size)
                bord = max(1.0, st["outline"] * size / st["size"])
                shad = st["shadow"] * size / st["size"]
                head = f"{{{pos}\\fs{int(round(size))}\\bord{bord:.1f}\\shad{shad:.1f}}}"
                if st.get("glow"):
                    gh = f"{{{pos}\\fs{int(round(size))}\\bord{bord * 3.2:.1f}\\blur{max(4, bord * 2.4):.1f}\\shad0}}"
                    ev.append(f"Dialogue: {L_GLOW},{_cs(s)},{_cs(e)},CapGlow,,0,0,0,,"
                              + gh + _word_text(toks, wi, em_set, st, colors, size, glow=True))
                    head = f"{{{pos}\\fs{int(round(size))}\\bord{bord:.1f}\\blur0.6\\shad0}}"
                if st.get("box"):
                    head = f"{{{pos}\\fs{int(round(size))}\\bord{st['outline'] * size / st['size']:.1f}\\shad0\\blur1}}"
                ev.append(f"Dialogue: {L_CAP},{_cs(s)},{_cs(e)},Cap,,0,0,0,,"
                          + head + _word_text(toks, wi, em_set, st, colors, size))
        else:
            cursor = 0.0
            for gi, g in enumerate(groups):
                nxt = groups[gi + 1][0]["s"] if gi + 1 < len(groups) else None
                pre = 0.12 if st["mode"] == "karaoke" else 0.05
                s = max(cursor, g[0]["s"] - pre)
                e = g[-1]["e"] + TAIL
                if nxt is not None:
                    e = min(e, max(s + MIN_EVENT, nxt - pre))
                e = min(max(e, s + (MIN_EVENT if st["mode"] == "karaoke" else 0.3)), dur)
                if s >= dur - 0.04:
                    continue
                cursor = e
                toks = _display_tokens(g, st)
                em_set = emph_sets[gi]
                wu = [_units(t, st["em"]) for t in toks]
                sp = _units(" ", st["em"])
                total = sum(wu) + sp * (len(wu) - 1)
                size, brk = base_size, None
                if st.get("two_line") and total * base_size * 1.05 > MAX_TEXT_W and len(toks) > 1:
                    brk = _split_two_lines(wu, sp)
                    total = max(sum(wu[:brk]) + sp * (brk - 1), sum(wu[brk:]) + sp * (len(wu) - brk - 1))
                size = _fit_size(total, base_size)
                bord = max(1.0, st["outline"] * size / st["size"])
                head = f"{{{pos}\\fs{int(round(size))}\\bord{bord:.1f}\\shad{st['shadow'] * size / st['size']:.1f}"
                rtl = _is_rtl(" ".join(toks))
                if st["mode"] == "karaoke" and not rtl:
                    body = f"{{\\kf{int(round((g[0]['s'] - s) * 100))}}}"
                    for j, w in enumerate(g):
                        nxt_s = g[j + 1]["s"] if j + 1 < len(g) else w["e"]
                        cs = max(1, int(round((nxt_s - w["s"]) * 100)))
                        col = ""
                        if j in em_set:
                            col = f"\\1c{_c(colors['emph'])}\\2c{_c(colors['text'])}\\fscx112\\fscy112"
                        else:
                            col = f"\\1c{_c(colors['accent'])}\\2c{_c(colors['text'])}\\fscx100\\fscy100"
                        sep = ""
                        if j < len(g) - 1:
                            sep = "\\N" if brk is not None and j == brk - 1 else " "
                        body += f"{{\\kf{cs}{col}}}{toks[j]}{sep}"
                    ev.append(f"Dialogue: {L_CAP},{_cs(s)},{_cs(e)},Cap,,0,0,0,,{head}}}{body}")
                else:                                              # minimal: whole line, fade in/out (also RTL karaoke: no sweep)
                    fade = int(st.get("fade_ms", 140))
                    order = _emit_order(len(toks), brk, rtl)
                    body = ""
                    for pos_i, j in enumerate(order):
                        t = toks[j]
                        dx = _run_break(pos_i, rtl)
                        col = colors["emph"] if j in em_set else colors["text"]
                        body += f"{{\\1c{_c(col)}\\fscx{100 + dx:g}}}{t}"
                        if pos_i < len(order) - 1:
                            body += "\\N" if brk is not None and pos_i == brk - 1 else " "
                    ev.append(f"Dialogue: {L_CAP},{_cs(s)},{_cs(e)},Cap,,0,0,0,,{head}\\fad({fade},{fade})}}{body}")

    # ---------------------------------------------------------------- hook, handle, bar
    if getattr(cfg, "hook", True) and hook:
        ev += _hook_events(hook, dur, cfg, st, layout_info, colors["accent"])
    ev += _handle_events(cfg, dur, cap_y)
    ev += _bar_events(cfg, dur, colors["accent"])
    ev.sort(key=lambda l: (int(l.split(":", 1)[1].split(",", 1)[0]), l.split(",", 2)[1]))
    return "\n".join(lines + ev) + "\n"


# --------------------------------------------------------------------------- ffmpeg filter fragment
def _esc_opt(s: str) -> str:
    """Level 1: escape for an option value inside a filter (the 'filename=' part)."""
    for ch in ("\\", "'", ":", "="):
        s = s.replace(ch, "\\" + ch)
    return s


def _esc_graph(s: str) -> str:
    """Level 2: escape for the filtergraph description itself."""
    for ch in ("\\", "'", "[", "]", ",", ";"):
        s = s.replace(ch, "\\" + ch)
    return s


def ass_filter(ass_path) -> str:
    """`ass=filename=...:fontsdir=...` safe inside -vf / -filter_complex (any path characters)."""
    p = os.path.abspath(str(ass_path))
    fd = os.path.abspath(str(FONTS_DIR))
    return f"ass=filename={_esc_graph(_esc_opt(p))}:fontsdir={_esc_graph(_esc_opt(fd))}"
