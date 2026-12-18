"""Configuration: one dataclass, style presets, niche profiles and layered precedence.

Precedence (lowest -> highest):
    built-in defaults < niche profile < style preset < clipper.toml < IN_* env vars < CLI flags < `extra`/--set overrides
Everything is reachable from the CLI (`--num-clips 8`), from env (`IN_NUM_CLIPS=8`, what the GitHub workflow uses),
from a config file, and from the single free-text `extra` workflow input ("num_clips=8 punch=strong").
"""
from __future__ import annotations

import argparse
import os
import shlex
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path

from .util import truthy


def opt(default, help="", choices=None):
    return field(default=default, metadata={"help": help, "choices": choices})


LAYOUTS = ["auto", "split", "pip", "fill", "blur", "talk", "duo", "letterbox", "crop"]
CAPTION_STYLES = ["auto", "pop", "karaoke", "minimal", "neon", "box", "bold"]
STYLES = ["auto", "hype", "clean", "podcast", "cinematic", "minimal"]


@dataclass
class Config:
    # ---- what to process
    url: str = opt("", "stream / video link or local file")
    mode: str = opt("auto", "auto | vod | live | analyze (find moments only) | rerender | preview | selftest | doctor",
                    ["auto", "vod", "live", "analyze", "rerender", "preview", "selftest", "doctor"])
    niche: str = opt("gaming", "what counts as a good moment", ["gaming", "irl", "podcast", "general"])
    style: str = opt("auto", "editing preset (bundles captions, zooms, grade, sfx...)", STYLES)
    prompt: str = opt("", "natural-language moment search, e.g. 'funny rage moments' or 'when he talks about the trade'")
    start: str = opt("", "VOD start HH:MM:SS")
    end: str = opt("", "VOD end HH:MM:SS")
    exact: bool = opt(False, "VOD: render exactly [start, end] as ONE clip (no moment search)")
    moments: str = opt("", "rerender: path to a moments.json written by an earlier run")
    pick: str = opt("", "rerender: comma separated ranks to render, e.g. 1,3,4 (default all)")

    # ---- selection
    num_clips: int = opt(5, "VOD: total clips | LIVE: clips per recorded segment")
    clip_len: int = opt(45, "target clip length in seconds")
    min_len: float = opt(0.0, "shortest clip (0 = auto)")
    max_len: float = opt(0.0, "longest clip (0 = auto)")
    length_mode: str = opt("adaptive", "adaptive = follow the hype envelope | fixed = always clip_len", ["adaptive", "fixed"])
    snap: bool = opt(True, "start/end clips on natural pauses")
    min_gap: float = opt(25.0, "minimum seconds between two picked moments")
    candidates: int = opt(0, "moments to deep-analyse (0 = auto)")
    min_score: float = opt(0.0, "drop moments scoring below this (0..1)")
    skip_intro: float = opt(0.0, "ignore the first N seconds of the range")
    skip_outro: float = opt(0.0, "ignore the last N seconds of the range")
    deep: str = opt("auto", "transcribe the WHOLE range and mine the transcript (best for podcasts)", ["auto", "on", "off"])
    keywords: str = opt("", "file with extra hype keywords (one per line)")

    # ---- signals
    chat: bool = opt(True, "use chat replay / live chat as a signal")
    heatmap: bool = opt(True, "use YouTube 'most replayed'")
    events: str = opt("auto", "audio-event model (laughter, screams, cheers)", ["auto", "on", "off"])
    visual: bool = opt(True, "use motion / scene-change analysis as a signal")
    chat_lag: float = opt(-1.0, "seconds chat reacts after the event (-1 = auto-calibrate)")

    # ---- live
    segment_minutes: float = opt(10.0, "LIVE: record this many minutes per segment")
    live_max_minutes: float = opt(330.0, "LIVE: stop after this many minutes per run")
    live_overlap: float = opt(40.0, "LIVE: seconds of the previous segment re-analysed so boundary moments are not lost")
    auto_continue: bool = opt(True, "LIVE: chain a new workflow run at the 6h limit")
    chain_index: int = opt(0, "(internal)")

    # ---- speech + LLM
    audio_language: str = opt("en", "YouTube audio track to download (en also matches en-US/en-GB; auto uses the default track)",
                              ["auto", "en", "en-US", "en-GB", "ur", "hi", "es", "fr", "de", "pt", "ja", "zh"])
    language: str = opt("auto", "speech/transcription language code (auto, en, ur, hi, ...)")
    whisper_model: str = opt("base", "tiny | base | small | medium | distil-small.en | distil-large-v3 | large-v3-turbo ...")
    speech_engine: str = opt("auto", "auto = Deepgram for supported explicit languages, then Cohere, else Whisper; Deepgram supports Hindi/Urdu. Unknown/mixed language stays on Whisper.", ["auto", "whisper", "deepgram", "cohere"])
    cohere_model: str = opt("cohere-transcribe-2.0-nano", "Cohere speech model: cohere-transcribe-2.0 (best accuracy) or cohere-transcribe-2.0-nano (smaller/faster)", ["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"])
    translate: bool = opt(False, "translate speech to English (captions + hooks)")
    llm: str = opt("auto", "auto | none | cohere | anthropic | openai | gemini | groq | openrouter | ollama | custom",
                   ["auto", "none", "cohere", "anthropic", "openai", "gemini", "groq", "openrouter", "ollama", "custom"])
    llm_model: str = opt("", "override the provider's default model")
    hook_language: str = opt("en", "language of the hook text / titles ('same' = speech language)")

    # ---- layout / reframing
    layout: str = opt("auto", "auto | split | pip | fill | blur | talk | duo | letterbox; podcast/IRL auto adapts per shot", LAYOUTS)
    facecam: str = opt("auto", "auto-detect the webcam, force its corner, or none",
                       ["auto", "none", "top-left", "top-right", "bottom-left", "bottom-right"])
    cam_size: float = opt(25.0, "forced corner: webcam width as % of the screen")
    cam_rect: str = opt("", "exact webcam rectangle 'x,y,w,h' as 0..1 fractions of the frame (beats auto-detect)")
    split_ratio: str = opt("auto", "share of the screen height used by the facecam in split layout (auto or 0.25-0.5)")
    game_fit: str = opt("auto", "gameplay panel: smart (follow action) | fill (static crop) | wide (whole frame + blur) | auto",
                        ["auto", "smart", "fill", "wide"])
    game_zoom: float = opt(1.0, "extra zoom on gameplay (1.0 = widest crop that fills the panel)")
    game_focus: str = opt("auto", "gameplay crop anchor: auto | left | center | right")
    focus: str = opt("auto", "letterbox/talk crop anchor: auto (face tracking) | center | left | right",
                     ["auto", "face", "center", "left", "right"])
    track: bool = opt(True, "dynamic camera (follow faces / action); off = static crops")
    face_detector: str = opt("ensemble", "ensemble = YuNet + MediaPipe fusion | yunet only | mediapipe only", ["ensemble", "yunet", "mediapipe"])
    pip_pos: str = opt("top-right", "pip layout: where the facecam bubble sits",
                       ["top-left", "top-right", "bottom-left", "bottom-right", "top-center"])
    pip_size: float = opt(0.34, "pip layout: bubble width as fraction of the output width")
    bg: str = opt("blur", "blur layout / letterbox background: blur | black", ["blur", "black"])

    # ---- captions + hook
    captions: bool = opt(True, "word-by-word captions")
    caption_style: str = opt("auto", "pop | karaoke | minimal | neon | box | bold", CAPTION_STYLES)
    caption_y: float = opt(0.0, "caption centre line as fraction of height (0 = style default, ~0.62 keeps clear of app UI)")
    caption_scale: float = opt(1.0, "caption size multiplier")
    caption_words: int = opt(0, "max words on screen at once (0 = style default)")
    caption_font: str = opt("", "font family override")
    caption_color: str = opt("", "text colour RRGGBB (empty = style default)")
    accent: str = opt("", "highlight colour RRGGBB (empty = style default)")
    emphasize: bool = opt(True, "colour key words (numbers, shouted words, LLM picks)")
    profanity: str = opt("mask", "keep | mask (stars in captions) | bleep (stars + beep in audio)", ["keep", "mask", "bleep"])
    hook: bool = opt(True, "hook headline at the start")
    hook_secs: float = opt(3.0, "seconds the hook stays on screen")
    hook_style: str = opt("auto", "box | text", ["auto", "box", "text"])
    watermark: str = opt("", "PNG logo to overlay")
    handle: str = opt("", "text watermark, e.g. @yourname")

    # ---- editing effects
    punch: str = opt("auto", "zoom punch-ins on emphasis / peaks", ["auto", "off", "subtle", "medium", "strong"])
    shake: str = opt("auto", "impact shake on the loudest peaks", ["auto", "on", "off"])
    grade: str = opt("auto", "colour finishing", ["auto", "none", "clean", "pop", "cinematic"])
    sharpen: float = opt(0.35, "sharpening strength after scaling (0..1)")
    progress_bar: str = opt("auto", "thin progress bar", ["auto", "on", "off"])
    sfx: str = opt("auto", "synthesised whoosh / hit sound effects", ["auto", "on", "off"])
    music: str = opt("", "music file or folder (auto-ducked under speech)")
    music_db: float = opt(-24.0, "music level in dB below full scale")
    tighten: str = opt("auto", "remove dead air between words (jump cuts)", ["auto", "off", "light", "medium"])
    jumpcut_zoom: str = opt("auto", "alternate a slight zoom on every jump cut", ["auto", "on", "off"])

    # ---- output
    resolution: int = opt(1080, "output width: 1080 = 1080x1920 | 1440 = 1440x2560", [1080, 1440])
    fps: str = opt("auto", "auto | 30 | 60")
    quality: str = opt("auto", "auto | fast | high | max (standard = fast)", ["auto", "fast", "standard", "high", "max"])
    loudness: float = opt(-14.0, "target loudness in LUFS")
    encoder: str = opt("auto", "FFmpeg encoder: auto | x264 | nvenc | vaapi | videotoolbox", ["auto", "x264", "nvenc", "vaapi", "videotoolbox"])
    post_encode: str = opt("off", "optional HandBrakeCLI second-pass compression; FFmpeg remains the main renderer", ["off", "handbrake"])
    out: str = opt("output", "output folder")
    work: str = opt("work", "scratch folder")
    jobs: int = opt(0, "parallel renders (0 = auto)")
    thumbnails: bool = opt(True, "write a cover JPG per clip")
    report: bool = opt(True, "write report.html + moments.json")
    debug: bool = opt(False, "save debug images (face tracks, crops)")
    config: str = opt("", "path to a clipper.toml / .json config file")

    # internal (not CLI)
    _explicit: set = field(default_factory=set, repr=False)

    def explicit(self, name):
        return name in self._explicit

    def to_dict(self):
        return {f.name: getattr(self, f.name) for f in fields(self) if not f.name.startswith("_")}


FIELD_NAMES = [f.name for f in fields(Config) if not f.name.startswith("_")]
FIELD_META = {f.name: f for f in fields(Config) if not f.name.startswith("_")}

# --------------------------------------------------------------------------- presets
# Only the keys listed are touched; anything the user sets explicitly wins.
NICHE_PROFILES = {
    "gaming": dict(layout="auto", game_fit="auto", min_gap=25.0, tighten="off", deep="off", events="auto", chat=True),
    "irl": dict(layout="auto", min_gap=25.0, tighten="off", deep="auto", chat=True),
    "podcast": dict(layout="auto", min_gap=40.0, tighten="light", deep="auto", chat=False, clip_len=50),
    "general": dict(layout="auto", min_gap=30.0, tighten="off", deep="auto"),
}

STYLE_PRESETS = {
    "hype": dict(caption_style="pop", punch="medium", shake="on", grade="pop", progress_bar="on", sfx="on",
                 hook_style="box", jumpcut_zoom="off"),
    "clean": dict(caption_style="bold", punch="subtle", shake="off", grade="clean", progress_bar="off", sfx="off",
                  hook_style="box", jumpcut_zoom="off"),
    "podcast": dict(caption_style="karaoke", punch="subtle", shake="off", grade="clean", progress_bar="on", sfx="off",
                    hook_style="box", jumpcut_zoom="on", tighten="light"),
    "cinematic": dict(caption_style="minimal", punch="off", shake="off", grade="cinematic", progress_bar="off", sfx="off",
                      hook_style="text", jumpcut_zoom="off", sharpen=0.25),
    "minimal": dict(caption_style="minimal", punch="off", shake="off", grade="none", progress_bar="off", sfx="off",
                    hook_style="text", jumpcut_zoom="off", hook=False),
}
AUTO_STYLE_FOR_NICHE = {"gaming": "hype", "irl": "clean", "podcast": "podcast", "general": "clean"}

# legacy / friendly aliases -> canonical values
VALUE_ALIASES = {
    "layout": {"crop": "letterbox", "plain": "letterbox", "cam-top": "split"},
    "quality": {"standard": "fast"},
    "game_fit": {"wide": "wide", "full": "fill"},
    "focus": {"face": "auto"},
}


# --------------------------------------------------------------------------- coercion
def _coerce(name, value):
    f = FIELD_META[name]
    t = f.type if isinstance(f.type, type) else {"str": str, "int": int, "float": float, "bool": bool}.get(str(f.type), str)
    if t is bool:
        return truthy(value)
    if t is int:
        if value in ("", None):
            return f.default
        return int(float(value))
    if t is float:
        if value in ("", None):
            return f.default
        return float(value)
    v = "" if value is None else str(value).strip()
    v = VALUE_ALIASES.get(name, {}).get(v.lower(), v)
    return v


def _validate(name, value):
    ch = FIELD_META[name].metadata.get("choices")
    if ch and value not in ch and str(value) not in [str(c) for c in ch]:
        raise SystemExit(f"Invalid value {value!r} for '{name}'. Allowed: {', '.join(map(str, ch))}")
    return value


def parse_extra(text: str) -> dict:
    """'num_clips=8 punch=strong caption-style=karaoke' -> {'num_clips': '8', ...}"""
    out = {}
    if not text or not text.strip():
        return out
    for tok in shlex.split(text.replace("\n", " ")):
        tok = tok.lstrip("-")
        if "=" not in tok:
            if tok:
                out[tok.replace("-", "_")] = "true"            # bare flag -> true
            continue
        k, v = tok.split("=", 1)
        out[k.strip().replace("-", "_")] = v.strip()
    return out


def _load_file(path):
    p = Path(path)
    if not p.exists():
        return {}
    try:
        if p.suffix == ".json":
            import json
            data = json.loads(p.read_text(encoding="utf-8"))
        else:
            try:
                import tomllib
            except ImportError:                                        # python < 3.11
                import tomli as tomllib                                # type: ignore
            data = tomllib.loads(p.read_text(encoding="utf-8"))
        if isinstance(data.get("clipper"), dict):
            data = data["clipper"]
        return {k.replace("-", "_"): v for k, v in data.items() if not isinstance(v, dict)}
    except Exception as e:
        raise SystemExit(f"Could not read config file {p}: {e}")


def build_config(argv=None, env=None) -> Config:
    env = os.environ if env is None else env
    ap = argparse.ArgumentParser(prog="clipper.py", description="Stream Clipper v3",
                                 argument_default=argparse.SUPPRESS, formatter_class=argparse.RawTextHelpFormatter)
    for name in FIELD_NAMES:
        f = FIELD_META[name]
        flag = "--" + name.replace("_", "-")
        ap.add_argument(flag, dest=name, nargs="?", const="true" if isinstance(f.default, bool) else None,
                        help=f"{f.metadata.get('help', '')} [default: {f.default!r}]".replace("%", "%%"))
        if isinstance(f.default, bool):
            ap.add_argument("--no-" + name.replace("_", "-"), dest=name, action="store_const", const="false",
                            help=argparse.SUPPRESS)
    ap.add_argument("--set", dest="_set", action="append", default=[], help="override any option: --set key=value")
    ns = vars(ap.parse_args(argv))
    set_list = ns.pop("_set", []) or []

    explicit = {}
    # 1) config file
    cfg_path = ns.get("config") or env.get("IN_CONFIG") or env.get("CLIPPER_CONFIG") or ""
    for cand in ([cfg_path] if cfg_path else []) + ["clipper.toml", "clipper.json"]:
        if cand and Path(cand).exists():
            for k, v in _load_file(cand).items():
                if k in FIELD_META:
                    explicit[k] = v
            break
    # 2) env IN_*
    for name in FIELD_NAMES:
        for key in (f"IN_{name.upper()}",) + (("IN_SNAP_SENTENCES",) if name == "snap" else ()):
            if env.get(key) not in (None, ""):
                explicit[name] = env[key]
    # 3) CLI
    for k, v in ns.items():
        if k in FIELD_META and v is not None:
            explicit[k] = v
    # 4) extra / --set
    extras = {}
    extras.update(parse_extra(env.get("IN_EXTRA", "")))
    for s in set_list:
        extras.update(parse_extra(s))
    for k, v in extras.items():
        if k not in FIELD_META:
            raise SystemExit(f"Unknown option '{k}' in extra/--set. See: python clipper.py --help")
        explicit[k] = v

    values = {n: FIELD_META[n].default for n in FIELD_NAMES}
    niche = _coerce("niche", explicit.get("niche", values["niche"]))
    _validate("niche", niche)
    style = _coerce("style", explicit.get("style", values["style"]))
    _validate("style", style)
    if style == "auto":
        style = AUTO_STYLE_FOR_NICHE.get(niche, "clean")
    values.update(NICHE_PROFILES.get(niche, {}))
    values.update(STYLE_PRESETS.get(style, {}))
    for k, v in explicit.items():
        values[k] = _validate(k, _coerce(k, v))
    values["niche"], values["style"] = niche, style
    cfg = Config(**values)
    cfg._explicit = set(explicit)
    return cfg
