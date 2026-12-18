"""Speech: faster-whisper transcription, profanity handling, keyword / text-hype features, caption emphasis,
fallback hooks and pause-aware boundary snapping.  All times are on the analysis timeline T (seconds)."""
from __future__ import annotations

import io
import os
import re
import threading
import wave
from dataclasses import dataclass, field

import numpy as np

from .util import clamp, log, warn

# --------------------------------------------------------------------------- data
@dataclass
class Transcript:
    text: str = ""
    words: list = field(default_factory=list)         # [{"w","s","e","p"?}]
    segments: list = field(default_factory=list)      # [{"s","e","text"}]
    language: str = ""


# --------------------------------------------------------------------------- transcription
_PUNCT_EDGE = "\"'“”‘’.,;:!?…()[]{}-–—"


class Transcriber:
    """Word-timed ASR router: Deepgram Nova-3 / Cohere cloud APIs, then local faster-whisper.

    Provider APIs are optional. Explicitly selected languages can use the relevant cloud backend;
    unknown or mixed-language audio stays on local Whisper unless the caller explicitly chooses a
    supported provider. Any provider error falls back to faster-whisper.
    """

    # Nova-3 language support. Urdu is a dedicated monolingual Nova-3 model; Hindi is also supported.
    # Keep this allow-list conservative and only pass explicit codes supported by Deepgram.
    DEEPGRAM_LANGS = {
        "af", "ar", "be", "bn", "bs", "bg", "ca", "zh", "zh-hk", "zh-cn", "hr", "cs", "da",
        "nl", "en", "et", "fi", "fr", "gl", "de", "el", "gu", "he", "hi", "hu", "id",
        "it", "ja", "kn", "ko", "lv", "lt", "mk", "ms", "mr", "no", "fa", "pl", "pt",
        "ro", "ru", "sr", "sk", "sl", "es", "sv", "tl", "ta", "te", "th", "tr", "uk",
        "ur", "vi", "xh", "zu",
    }
    COHERE_LANGS = {"en", "fr", "de", "it", "es", "pt", "el", "nl", "pl", "zh", "ja", "ko", "vi", "ar"}
    DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"
    COHERE_URL = "https://api.cohere.com/v2/audio/transcriptions"

    def __init__(self, model_name="base", language="auto", translate=False, threads=None, device="auto",
                 speech_engine="auto", cohere_model="cohere-transcribe-2.0-nano"):
        self.model_name = model_name or "base"
        raw_lang = str(language or "auto").strip().lower()
        self.language = None if raw_lang in ("", "auto", "none") else raw_lang
        self.translate = bool(translate)
        self.threads = threads or (os.cpu_count() or 2)
        self.device = device
        self.speech_engine = str(speech_engine or "auto").lower()
        self.cohere_model = cohere_model or "cohere-transcribe-2.0-nano"
        self._model = None
        self._batched = None
        self._lock = threading.Lock()
        self.failed = None
        self._deepgram_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
        self._cohere_key = os.getenv("COHERE_API_KEY", "").strip()
        self._deepgram_failed = False
        self._cohere_failed = False
        self._active_engine = self._choose_engine()

    def _choose_engine(self):
        if self.speech_engine == "whisper":
            return "whisper"
        if self.translate:
            if self.speech_engine in ("deepgram", "cohere"):
                warn(f"{self.speech_engine} transcription is not used in translation mode; using Whisper")
            return "whisper"

        language = self.language
        language_supported_by_deepgram = bool(language and language.lower() in self.DEEPGRAM_LANGS)
        language_supported_by_cohere = bool(language and language.lower() in self.COHERE_LANGS)

        if self.speech_engine == "deepgram":
            if self._deepgram_key and language_supported_by_deepgram:
                return "deepgram"
            reason = "DEEPGRAM_API_KEY is missing" if not self._deepgram_key else f"Deepgram Nova-3 does not support explicit language '{language}' in this router"
            warn(f"speech_engine=deepgram selected but {reason}; using Whisper")
            return "whisper"
        if self.speech_engine == "cohere":
            if self._cohere_key and language_supported_by_cohere:
                return "cohere"
            reason = "COHERE_API_KEY is missing" if not self._cohere_key else f"Cohere does not list '{language}' as supported"
            warn(f"speech_engine=cohere selected but {reason}; using Whisper")
            return "whisper"
        if self.speech_engine != "auto":
            warn(f"unknown speech engine '{self.speech_engine}', using Whisper")
            return "whisper"

        # Prefer Deepgram for explicit languages, including Hindi/Urdu. Cohere is the next optional
        # cloud route; automatic/mixed language deliberately remains on local Whisper.
        if self._deepgram_key and language_supported_by_deepgram:
            return "deepgram"
        if self._cohere_key and language_supported_by_cohere:
            return "cohere"
        return "whisper"

    @property
    def engine_label(self):
        if self._active_engine == "deepgram":
            return f"Deepgram Nova-3 ({self.language})"
        if self._active_engine == "cohere":
            return f"Cohere {self.cohere_model}"
        return f"faster-whisper '{self.model_name}'"

    @property
    def available(self) -> bool:
        return self.failed is None

    def _load(self):
        if self._model is None and self.failed is None:
            try:
                self._load_model()
            except Exception as e:
                self.failed = f"{type(e).__name__}: {str(e)[:160]}"
                warn(f"whisper '{self.model_name}' unavailable ({self.failed}) - continuing without transcripts/captions")
        return self._model

    def _load_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            dev = self.device
            ctype = "int8"
            if dev == "auto":
                try:
                    import ctranslate2
                    if ctranslate2.get_cuda_device_count() > 0:
                        dev, ctype = "cuda", "float16"
                    else:
                        dev = "cpu"
                except Exception:
                    dev = "cpu"
            elif dev == "cuda":
                ctype = "float16"
            log(f"loading whisper '{self.model_name}' on {dev} ({ctype})")
            self._model = WhisperModel(self.model_name, device=dev, compute_type=ctype, cpu_threads=self.threads)
            try:
                from faster_whisper import BatchedInferencePipeline
                self._batched = BatchedInferencePipeline(model=self._model)
            except Exception:
                self._batched = None
        return self._model

    @staticmethod
    def _wav_bytes(samples):
        """Cohere accepts WAV; send mono 16 kHz PCM16 to keep each chunk well below 25 MB."""
        x = np.asarray(samples)
        if x.ndim > 1:
            x = x.mean(axis=-1)
        if x.dtype == np.int16:
            pcm = x.astype("<i2", copy=False)
        else:
            x = np.nan_to_num(x.astype(np.float32), copy=False)
            pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
        bio = io.BytesIO()
        with wave.open(bio, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm.tobytes())
        return bio.getvalue()

    def _deepgram_transcribe(self, samples, offset=0.0, prompt=None) -> Transcript:
        """Send a short PCM WAV chunk to Deepgram Nova-3 and preserve per-word timestamps."""
        import requests
        if not self._deepgram_key:
            raise RuntimeError("DEEPGRAM_API_KEY is not configured")
        audio = self._wav_bytes(samples)
        # Pipeline chunks are normally 10 minutes / ~19 MB; keep accidental huge uploads bounded.
        if len(audio) > 100 * 1024 * 1024:
            raise RuntimeError("Deepgram WAV chunk exceeds the 100 MB safety limit; reduce chunk_s")
        lang = (self.language or "").lower()
        if lang not in self.DEEPGRAM_LANGS:
            raise RuntimeError(f"Deepgram Nova-3 requires a supported explicit language; got '{lang or 'auto'}'")
        params = {
            "model": "nova-3",
            "language": lang,
            "smart_format": "true",
            "punctuate": "true",
        }
        response = requests.post(
            self.DEEPGRAM_URL,
            params=params,
            headers={"Authorization": f"Token {self._deepgram_key}", "Content-Type": "audio/wav"},
            data=audio,
            timeout=(30, 300),
        )
        if not response.ok:
            body = (response.text or "")[:500]
            raise RuntimeError(f"Deepgram API HTTP {response.status_code}: {body}")
        payload = response.json()
        try:
            alt = payload["results"]["channels"][0]["alternatives"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Deepgram response did not contain a transcript alternative") from exc
        words = []
        for item in alt.get("words") or []:
            text = str(item.get("punctuated_word") or item.get("word") or "").strip()
            if not text:
                continue
            try:
                a, b = float(item["start"]), float(item["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if b <= a:
                continue
            words.append({"w": text, "s": a + offset, "e": b + offset,
                          "p": float(item.get("confidence", 1.0) or 1.0)})
        words = _drop_repeats(words)
        text = str(alt.get("transcript") or " ".join(w["w"] for w in words)).strip()
        segments = ([{"s": words[0]["s"], "e": words[-1]["e"], "text": text}] if words else [])
        detected = str(payload.get("metadata", {}).get("detected_language") or lang)
        return Transcript(text, words, segments, detected)

    def _cohere_transcribe(self, samples, offset=0.0, prompt=None) -> Transcript:
        import requests
        audio = self._wav_bytes(samples)
        if len(audio) > 24 * 1024 * 1024:
            raise RuntimeError("Cohere audio chunk exceeds safe 24 MB upload size; reduce chunk_s")
        lang = self.language or "auto"
        data = [
            ("model", self.cohere_model),
            ("language", lang),
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
            ("transcript_mode", "verbatim"),
        ]
        headers = {"Authorization": f"Bearer {self._cohere_key}"}
        response = requests.post(self.COHERE_URL, headers=headers, data=data,
                                 files={"file": ("audio.wav", audio, "audio/wav")}, timeout=(30, 240))
        if not response.ok:
            body = (response.text or "")[:500]
            raise RuntimeError(f"Cohere API HTTP {response.status_code}: {body}")
        payload = response.json()
        words = []
        for item in payload.get("words") or []:
            text = str(item.get("word") or item.get("text") or "").strip()
            if not text:
                continue
            try:
                a, b = float(item["start"]), float(item["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if b <= a:
                continue
            words.append({"w": text, "s": a + offset, "e": b + offset, "p": 1.0})
        words = _drop_repeats(words)
        text = str(payload.get("text") or " ".join(w["w"] for w in words)).strip()
        if words:
            segments = [{"s": words[0]["s"], "e": words[-1]["e"], "text": text}]
        else:
            segments = []
        return Transcript(text, words, segments, str(payload.get("language") or lang))

    def transcribe(self, samples, offset=0.0, prompt=None) -> Transcript:
        x = np.asarray(samples)
        if x.dtype == np.int16:
            x = x.astype(np.float32) / 32768.0
        x = x.astype(np.float32)
        if x.ndim > 1:
            x = x.mean(axis=-1)
        if len(x) < 16000 * 0.5:
            return Transcript()
        with self._lock:
            if self._active_engine == "deepgram":
                try:
                    return self._deepgram_transcribe(x, offset=offset, prompt=prompt)
                except Exception as e:
                    # A transient Deepgram failure should not kill a clip or discard captions.
                    self._deepgram_failed = True
                    if self._cohere_key and self.language in self.COHERE_LANGS and not self.translate:
                        self._active_engine = "cohere"
                        warn("Deepgram transcription failed; trying Cohere fallback:", str(e)[:180])
                    else:
                        self._active_engine = "whisper"
                        warn("Deepgram transcription failed; falling back to faster-whisper:", str(e)[:180])
            if self._active_engine == "cohere":
                try:
                    return self._cohere_transcribe(x, offset=offset, prompt=prompt)
                except Exception as e:
                    self._cohere_failed = True
                    self._active_engine = "whisper"
                    warn("Cohere transcription failed; falling back to faster-whisper:", str(e)[:180])
            model = self._load()
            if model is None:
                return Transcript()
            kw = dict(language=self.language, task="translate" if self.translate else "transcribe",
                      word_timestamps=True, beam_size=1, condition_on_previous_text=False,
                      vad_filter=True, vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=200))
            if prompt:
                kw["initial_prompt"] = prompt
            try:
                if self._batched is not None and len(x) > 16000 * 90:
                    segs, info = self._batched.transcribe(x, batch_size=8, **kw)
                else:
                    segs, info = model.transcribe(x, **kw)
                segs = list(segs)
            except Exception as e:
                warn("transcription failed:", str(e)[:160])
                return Transcript()
        return _build_transcript(segs, offset, getattr(info, "language", "") or "")

    def transcribe_chunks(self, samples, chunk_s=600, overlap_s=5, offset=0.0, log_every=True) -> Transcript:
        """Whole-range transcription of long audio with de-duplication across chunk overlaps."""
        x = np.asarray(samples)
        sr = 16000
        n = len(x)
        total = Transcript()
        pos = 0
        k = 0
        while pos < n:
            a = max(0, pos - (overlap_s * sr if pos else 0))
            b = min(n, pos + (chunk_s + overlap_s) * sr)
            last = b >= n
            tr = self.transcribe(x[a:b], offset=offset + a / sr)
            keep_from, keep_to = offset + pos / sr, (None if last else offset + (pos + chunk_s * sr) / sr)
            words = [w for w in tr.words if w["s"] >= keep_from - 1e-6 and (keep_to is None or w["s"] < keep_to)]
            segs = [s for s in tr.segments if s["e"] > keep_from and (keep_to is None or s["s"] < keep_to)]
            total.words += words
            total.segments += segs
            total.language = total.language or tr.language
            k += 1
            if log_every:
                log(f"  transcribed chunk {k} ({min(n, pos + chunk_s * sr) / sr / 60:.0f} min done)")
            pos += chunk_s * sr
        total.text = " ".join(s["text"] for s in total.segments).strip()
        return total


def _build_transcript(segs, offset, lang) -> Transcript:
    words, out_segs = [], []
    for s in segs:
        if getattr(s, "no_speech_prob", 0) > 0.6 and getattr(s, "avg_logprob", 0) < -1.0:
            continue
        if getattr(s, "compression_ratio", 0) > 2.6:
            continue
        txt = (s.text or "").strip()
        if not txt:
            continue
        out_segs.append({"s": float(s.start) + offset, "e": float(s.end) + offset, "text": txt})
        for w in (s.words or []):
            t = (w.word or "").strip()
            if t:
                words.append({"w": t, "s": float(w.start) + offset, "e": float(w.end) + offset,
                              "p": float(getattr(w, "probability", 1.0) or 1.0)})
    words = _drop_repeats(words)
    return Transcript(" ".join(s["text"] for s in out_segs).strip(), words, out_segs, lang)


def _drop_repeats(words, run=6):
    """Whisper sometimes loops the same token on music/noise; drop runs longer than `run`."""
    out, i = [], 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and _core(words[j + 1]["w"]) == _core(words[i]["w"]):
            j += 1
        out += words[i:j + 1] if (j - i + 1) <= run else words[i:i + 1]
        i = j + 1
    return out


def _core(w):
    return str(w).strip(_PUNCT_EDGE).lower()


def words_in(words, t0, t1):
    return [w for w in words if w["e"] > t0 and w["s"] < t1]


def text_of(words):
    return " ".join(w["w"] for w in words)


# --------------------------------------------------------------------------- profanity
PROFANITY = {
    "fuck", "fucks", "fucked", "fucking", "fucker", "fuckers", "motherfucker", "motherfucking", "fck", "fuk", "fuckin",
    "shit", "shits", "shitty", "bullshit", "shitting", "dipshit", "bitch", "bitches", "bitching", "asshole", "assholes",
    "dick", "dicks", "dickhead", "cock", "cocks", "pussy", "cunt", "cunts", "bastard", "slut", "whore", "wtf", "stfu",
    "nigga", "niggas", "nigger", "niggers", "faggot", "faggots", "fag", "retard", "retarded",
    "madarchod", "behenchod", "bhenchod", "chutiya", "chutiye", "gandu", "bhosdike", "bhosdi", "lund", "randi",
    "puta", "putas", "mierda", "joder", "cabron", "pendejo", "pendeja", "coño", "carajo",
}
_PROF_STEMS = ("fuck", "shit")


def is_profane(word) -> bool:
    c = _core(word)
    if not c:
        return False
    if c in PROFANITY:
        return True
    return any(c.startswith(s) and len(c) <= len(s) + 4 for s in _PROF_STEMS)


def mask_word(word) -> str:
    """'Fucking,' -> 'F******,' (keeps first letter and surrounding punctuation)."""
    m = re.match(r"^([^A-Za-z0-9À-ɏ]*)(.+?)([^A-Za-z0-9À-ɏ]*)$", str(word), re.S)
    if not m:
        return str(word)
    pre, core, post = m.groups()
    return pre + core[0] + "*" * max(2, len(core) - 1) + post


def apply_profanity(words, mode="mask"):
    """-> (words_out, bleep_ranges). keep = untouched | mask = stars in captions | bleep = stars + audio ranges."""
    if mode == "keep":
        return [dict(w) for w in words], []
    out, ranges = [], []
    for w in words:
        w2 = dict(w)
        if is_profane(w["w"]):
            w2["w"] = mask_word(w["w"])
            w2["prof"] = True
            if mode == "bleep":
                ranges.append((w["s"], w["e"]))
        out.append(w2)
    return out, ranges


# --------------------------------------------------------------------------- hype vocabulary + text features
HYPE_KEYWORDS = [
    "haha", "lol", "lmao", "no way", "what the", "oh my god", "omg", "bro", "dude", "crazy", "insane", "unreal",
    "holy", "wtf", "let's go", "lets go", "clutch", "ace", "wow", "are you kidding", "i can't", "i cant", "shut up",
    "stop it", "what", "did you see", "look at", "watch this", "oh no", "oh my", "you won't believe", "never seen",
    "worst", "best", "hate", "love", "dead", "dying", "screaming", "scary", "jump", "scared", "rage", "angry",
    # Hindi / Urdu (romanised)
    "yaar", "bhai", "kya", "arre", "are yaar", "wah", "waah", "pagal", "zabardast", "kamaal", "ufff", "hai allah",
    "oye", "abbe", "kasam", "sach mein", "sachi",
]
ALERT_PATTERNS = [
    r"thank(?:s| you) (?:so much )?for the (?:sub|follow|bits|donation|raid|gift)", r"just (?:subscribed|followed|resubbed)",
    r"gifted (?:a )?sub", r"welcome (?:in |to the stream|back)", r"\bbe right back\b", r"\bbrb\b", r"\bsponsor",
    r"promo code", r"use code\b", r"link in (?:the )?(?:description|bio)", r"\bsubscribe\b", r"like and subscribe",
    r"drop a follow", r"hit that (?:like|follow)", r"don'?t forget to (?:follow|subscribe)", r"turn on notifications",
    r"how(?:'s| is) everyone (?:doing|doin)", r"hey chat", r"starting soon",
]
_ALERT_RE = re.compile("|".join(ALERT_PATTERNS), re.I)
FILLERS = {"um", "uh", "uhh", "umm", "er", "erm", "like", "you know", "i mean", "so", "basically", "actually", "literally"}
_extra_keywords: list = []


def load_keywords(path):
    """Extra hype keywords from a text file (one per line). Returns how many were added."""
    global _extra_keywords
    if not path or not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        _extra_keywords = [ln.strip().lower() for ln in f if ln.strip() and not ln.startswith("#")]
    return len(_extra_keywords)


def keyword_score(text, extra=None) -> float:
    t = (text or "").lower()
    kws = HYPE_KEYWORDS + _extra_keywords + [k.lower() for k in (extra or [])]
    hits = sum(t.count(k) for k in kws)
    return float(min(1.0, hits / 5 + t.count("!") / 6))


def text_features(words, t0, t1) -> dict:
    ws = words_in(words, t0, t1)
    dur = max(1e-3, t1 - t0)
    text = text_of(ws)
    n = len(ws)
    low = text.lower()
    letters = [c for c in text if c.isalpha()]
    caps = (sum(c.isupper() for c in letters) / len(letters)) if len(letters) > 8 else 0.0
    laughs = len(re.findall(r"\b(?:ha(?:ha)+|he(?:he)+|lol|lmao|lmfao|kek|haha+)\b", low))
    toks = [_core(w["w"]) for w in ws]
    rep = 0.0
    if n >= 6:
        rep = 1.0 - len(set(toks)) / n
    voiced = sum(min(w["e"], t1) - max(w["s"], t0) for w in ws)
    out = {
        "n_words": n, "speech_rate": n / dur, "exclaim": text.count("!"), "caps_ratio": caps,
        "laugh_tokens": laughs, "profanity": sum(is_profane(w["w"]) for w in ws), "questions": text.count("?"),
        "repeat_ratio": rep, "filler_ratio": (sum(t in FILLERS for t in toks) / n) if n else 0.0,
        "keyword": keyword_score(text), "alert": 1.0 if _ALERT_RE.search(text) else 0.0,
        "dead_air": float(clamp(1.0 - voiced / dur, 0, 1)),
    }
    out["hype"] = text_hype(out)
    return out


def text_hype(f) -> float:
    """0..1 'something is happening in the words' score from text features."""
    rate = clamp(f["speech_rate"] / 4.0, 0, 1)
    s = (0.30 * f["keyword"] + 0.18 * clamp(f["exclaim"] / 4, 0, 1) + 0.14 * rate
         + 0.12 * clamp(f["laugh_tokens"] / 2, 0, 1) + 0.10 * clamp(f["caps_ratio"] * 2, 0, 1)
         + 0.08 * clamp(f["profanity"] / 3, 0, 1) + 0.08 * clamp(f["questions"] / 3, 0, 1))
    s *= 1.0 - 0.6 * f["alert"]
    s *= 1.0 - 0.5 * f["dead_air"]
    s *= 1.0 - 0.4 * clamp(f["filler_ratio"] * 3, 0, 1)
    return float(clamp(s, 0, 1))


# --------------------------------------------------------------------------- caption emphasis
_INTENSIFIERS = {"never", "always", "insane", "crazy", "impossible", "unbelievable", "literally", "worst", "best",
                 "biggest", "million", "billion", "thousand", "free", "dead", "killed", "won", "lost", "wrong", "stop"}


def mark_emphasis(words, extra=None, max_frac=0.2):
    """Flag key words ("emph": True) - numbers, SHOUTED words, intensifiers, keyword hits, LLM picks."""
    ex = {_core(w) for w in (extra or [])}
    scored = []
    for i, w in enumerate(words):
        core = w["w"].strip(_PUNCT_EDGE)
        c = core.lower()
        s = 0
        if c in ex:
            s = 5
        elif any(ch.isdigit() for ch in core):
            s = 4
        elif core.isalpha() and core.isupper() and len(core) >= 3:
            s = 3
        elif c in _INTENSIFIERS:
            s = 2
        elif w["w"].endswith("!") and len(core) >= 4:
            s = 1
        if s:
            scored.append((s, len(core), i))
    cap = max(1, int(len(words) * max_frac)) if words else 0
    keep = {i for _, _, i in sorted(scored, reverse=True)[:cap]}
    return [dict(w, emph=(i in keep) or bool(w.get("emph"))) for i, w in enumerate(words)]


# --------------------------------------------------------------------------- hooks / titles (offline fallbacks)
HOOK_POOL = {
    "gaming": ["YOU WON'T BELIEVE THIS PLAY", "THIS WAS INSANE", "WAIT FOR THE REACTION", "HOW DID HE DO THAT?!", "CHAT WENT CRAZY"],
    "irl": ["THIS GOT OUT OF HAND", "NOBODY EXPECTED THIS", "WATCH WHAT HAPPENS NEXT", "HE CAN'T BE SERIOUS", "THIS WENT WRONG FAST"],
    "podcast": ["THIS TAKE IS WILD", "HE SAID WHAT?!", "NOBODY TALKS ABOUT THIS", "THIS CHANGES EVERYTHING", "LISTEN TO THIS"],
    "general": ["WAIT FOR IT", "THIS IS WILD", "WATCH THIS", "YOU NEED TO SEE THIS", "NOBODY SAW THIS COMING"],
}


def fallback_hook(text, niche="gaming", idx=0, prompt="") -> str:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if 3 <= len(s.split()) <= 22]
    if sents:
        def score(z):
            return ((("!" in z) * 2 + ("?" in z) * 1.5 + keyword_score(z) * 3 + (0.8 if any(ch.isdigit() for ch in z) else 0)
                     - is_profane_count(z) * 2 - abs(len(z.split()) - 6) * 0.12))
        best = max(sents, key=score)
        return " ".join(best.split()[:8]).rstrip(".,")
    pool = HOOK_POOL.get(niche, HOOK_POOL["general"])
    return pool[idx % len(pool)]


def is_profane_count(text) -> int:
    return sum(is_profane(t) for t in (text or "").split())


def fallback_title(text, maxlen=70) -> str:
    s = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    t = (s[0] if s else "").strip()
    if len(t) > maxlen:
        t = t[: maxlen - 1].rsplit(" ", 1)[0] + "…"
    return t


# --------------------------------------------------------------------------- boundary snapping
def _boundaries(words):
    """(sentence/pause start times, sentence/pause end times) derived from word timing + punctuation."""
    starts, ends = [], []
    for i, w in enumerate(words):
        prev_end = words[i - 1]["e"] if i else None
        gap = (w["s"] - prev_end) if prev_end is not None else 9.0
        prev_term = bool(i) and words[i - 1]["w"].rstrip("\"'”’)").endswith((".", "?", "!", "…", "。", "？", "！"))
        if gap >= 0.35 or (prev_term and gap >= 0.12) or i == 0:
            starts.append(w["s"])
        nxt = words[i + 1] if i + 1 < len(words) else None
        ngap = (nxt["s"] - w["e"]) if nxt else 9.0
        term = w["w"].rstrip("\"'”’)").endswith((".", "?", "!", "…", "。", "？", "！"))
        if ngap >= 0.35 or (term and ngap >= 0.12) or nxt is None:
            ends.append(w["e"])
    return starts, ends


def snap_to_pauses(words, t0, t1, tol=3.0, min_len=None, max_len=None):
    """Move clip boundaries to natural pauses without cutting words. Start prefers earlier (keeps the setup),
    end prefers later (keeps the payoff)."""
    ws = [w for w in words if w["e"] > t0 - tol - 1 and w["s"] < t1 + tol + 1]
    if len(ws) < 3:
        return t0, t1
    starts, ends = _boundaries(ws)
    best, bs = None, t0
    for c in starts:
        d = c - t0
        if abs(d) <= tol:
            cost = abs(d) * (1.0 if d <= 0 else 1.5)
            if best is None or cost < best:
                best, bs = cost, c
    best, be = None, t1
    for c in ends:
        d = c - t1
        if abs(d) <= tol:
            cost = abs(d) * (1.0 if d >= 0 else 1.5)
            if best is None or cost < best:
                best, be = cost, c
    # breathing room, never into the neighbouring word
    prev = [w["e"] for w in ws if w["e"] <= bs + 1e-6]
    nxt = [w["s"] for w in ws if w["s"] >= be - 1e-6]
    ns = max(bs - 0.25, (max(prev) + 0.02) if prev and max(prev) < bs else bs - 0.25)
    ne = min(be + 0.40, (min(nxt) - 0.02) if nxt and min(nxt) > be else be + 0.40)
    ns, ne = min(ns, bs), max(ne, be)
    dur = ne - ns
    if (min_len and dur < min_len) or (max_len and dur > max_len):
        return t0, t1
    return float(max(0.0, ns)), float(ne)
