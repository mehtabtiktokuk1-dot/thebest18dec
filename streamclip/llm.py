"""LLM layer: provider auto-detection, resilient JSON calls, candidate scoring (+ boundary refinement) and
whole-transcript mining.  Every function is fail-soft: if the LLM is missing or answers garbage, the pipeline
simply keeps its signal-based scores."""
from __future__ import annotations

import json
import os
import re
import time

from .util import clamp, log, warn

OPENAI_COMPAT = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o-mini"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "gemini-2.5-flash"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "google/gemini-2.5-flash"),
    "ollama": ("http://localhost:11434/v1", "OLLAMA_API_KEY", "llama3.1"),
}
COHERE_MODELS = ["command-a-03-2025", "command-r-plus-08-2024", "command-r-08-2024"]
ANTHROPIC_MODEL = "claude-haiku-5-5"
AUTO_ORDER = ["cohere", "anthropic", "openai", "gemini", "groq", "openrouter", "ollama", "custom"]

NICHE_HINT = {
    "gaming": "a gaming live stream. Best moments: clutch plays, rage, funny fails, big reactions, shocking events, trash talk, jump scares, wins/losses with emotion.",
    "irl": "an IRL / just-chatting stream. Best moments: funny stories, confrontations, surprising events, strong reactions, awkward or heated exchanges.",
    "podcast": "a podcast / interview. Best moments: bold opinions, surprising facts, emotional or personal stories, funny exchanges, quotable one-liners, disagreements.",
    "general": "a video. Best moments: surprising, funny, emotional, controversial or highly quotable stretches that stand alone.",
}


def parse_json_loose(text):
    """Parse JSON from model output that may have code fences, leading prose or trailing commas."""
    if text is None:
        return None
    t = str(text).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.M).strip()
    for cand in (t, _first_balanced(t)):
        if not cand:
            continue
        for fix in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                return json.loads(fix)
            except Exception:
                pass
    return None


def _first_balanced(t):
    start = None
    for i, ch in enumerate(t):
        if ch in "{[":
            start = i
            break
    if start is None:
        return None
    open_ch = t[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth, in_str, esc = 0, False, False
    for j in range(start, len(t)):
        c = t[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return t[start:j + 1]
    return None


class LLM:
    def __init__(self, provider=None, model="", key="", base_url=""):
        self.provider, self.model, self.key, self.base_url = provider, model, key, base_url

    @property
    def available(self):
        return bool(self.provider)

    @property
    def name(self):
        return f"{self.provider}:{self.model}" if self.provider else "none"

    @classmethod
    def from_config(cls, cfg, env=None):
        env = os.environ if env is None else env
        want = (getattr(cfg, "llm", "auto") or "auto").lower()
        model_override = getattr(cfg, "llm_model", "") or env.get("LLM_MODEL", "")
        if want == "none":
            return cls()
        order = AUTO_ORDER if want == "auto" else [want]
        for p in order:
            if p == "cohere" and env.get("COHERE_API_KEY"):
                return cls("cohere", model_override or env.get("COHERE_MODEL", ""), env["COHERE_API_KEY"])
            if p == "anthropic" and env.get("ANTHROPIC_API_KEY"):
                return cls("anthropic", model_override or env.get("ANTHROPIC_MODEL", ANTHROPIC_MODEL), env["ANTHROPIC_API_KEY"])
            if p in OPENAI_COMPAT:
                base, keyname, dm = OPENAI_COMPAT[p]
                key = env.get(keyname) or (env.get("GOOGLE_API_KEY") if p == "gemini" else "")
                if p == "ollama":
                    if env.get("OLLAMA_HOST") or want == "ollama":
                        host = env.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
                        return cls("ollama", model_override or dm, "ollama", host + "/v1")
                    continue
                if key:
                    return cls(p, model_override or dm, key, base)
            if p == "custom" and env.get("LLM_BASE_URL"):
                return cls("custom", model_override or env.get("LLM_MODEL", ""), env.get("LLM_API_KEY", ""), env["LLM_BASE_URL"].rstrip("/"))
        return cls()

    # ------------------------------------------------------------------ calls
    def json(self, system, prompt, max_tokens=2500, retries=3):
        if not self.available:
            return None
        try:
            if self.provider == "cohere":
                return self._cohere(system, prompt, max_tokens, retries)
            if self.provider == "anthropic":
                return self._anthropic(system, prompt, max_tokens, retries)
            return self._openai(system, prompt, max_tokens, retries)
        except Exception as e:
            warn(f"LLM ({self.provider}) error:", str(e)[:200])
            return None

    def _post(self, url, headers, body, retries):
        import requests
        for attempt in range(retries):
            try:
                r = requests.post(url, headers=headers, json=body, timeout=120)
            except Exception as e:
                log(f"{self.provider} network error:", str(e)[:100])
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(30, 4 * (2 ** attempt)))
                continue
            log(f"{self.provider} {self.model} -> HTTP {r.status_code}: {r.text[:200]}")
            return {"_http": r.status_code}
        return None

    def _cohere(self, system, prompt, max_tokens, retries):
        models = [self.model] if self.model else COHERE_MODELS
        for m in models:
            d = self._post("https://api.cohere.com/v2/chat",
                           {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
                           {"model": m, "temperature": 0.3, "max_tokens": max_tokens,
                            "response_format": {"type": "json_object"},
                            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]},
                           retries)
            if d and "message" in d:
                parsed = parse_json_loose(d["message"]["content"][0]["text"])
                if parsed is not None:
                    self.model = m
                    return parsed
        return None

    def _anthropic(self, system, prompt, max_tokens, retries):
        d = self._post("https://api.anthropic.com/v1/messages",
                       {"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                       {"model": self.model, "max_tokens": max_tokens, "temperature": 0.3,
                        "system": system + "\nRespond with a single JSON object only, no prose, no code fences.",
                        "messages": [{"role": "user", "content": prompt}]}, retries)
        if d and d.get("content"):
            return parse_json_loose("".join(b.get("text", "") for b in d["content"] if b.get("type") == "text"))
        return None

    def _openai(self, system, prompt, max_tokens, retries):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        body = {"model": self.model, "temperature": 0.3, "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        d = self._post(self.base_url + "/chat/completions", headers, body, retries)
        if d and d.get("_http") in (400, 422):                               # server may reject response_format
            body.pop("response_format")
            d = self._post(self.base_url + "/chat/completions", headers, body, retries)
        if d and d.get("choices"):
            return parse_json_loose(d["choices"][0]["message"]["content"])
        return None


# --------------------------------------------------------------------------- candidate scoring
SYSTEM = ("You are a top short-form video editor (TikTok / YouTube Shorts / Reels) who picks the moments that make "
          "people stop scrolling, and trims them precisely. You are calibrated: most candidates are average (3-5); "
          "only genuinely standout moments get 8+. Reply with JSON only.")


def _fmt_words(words, t0, t1, every=1):
    """Transcript with [t] stamps at sentence starts so the model can choose boundaries."""
    out, last_stamp = [], -99
    for i, w in enumerate(words):
        if w["e"] < t0 or w["s"] > t1:
            continue
        if not out or w["s"] - last_stamp >= 4.0 or (i and words[i - 1]["w"].rstrip().endswith((".", "?", "!"))):
            out.append(f"[{w['s']:.1f}]")
            last_stamp = w["s"]
        out.append(w["w"])
    return " ".join(out)


def _clean_tags(tags):
    out = []
    for t in (tags or [])[:6]:
        t = re.sub(r"[^\w#]", "", str(t))
        if t and not t.startswith("#"):
            t = "#" + t
        if len(t) > 1:
            out.append(t)
    return out[:5]


def _num(v, lo=0.0, hi=10.0, default=0.0):
    try:
        return clamp(float(v), lo, hi)
    except Exception:
        return default


def _validate_item(it, c):
    ws, we = c["win_start"], c["win_end"]
    out = {
        "score": _num(it.get("score")),
        "dims": {k: _num(it.get(k)) for k in ("hook_strength", "emotion", "humor", "story", "shareability")},
        "complete": bool(it.get("complete", True)),
        "hook": " ".join(str(it.get("hook") or "").split()[:10]).strip(" \"'"),
        "title": str(it.get("title") or "").strip()[:90],
        "description": str(it.get("description") or "").strip()[:200],
        "tags": _clean_tags(it.get("tags")),
        "emphasis": [str(x).strip().lower() for x in (it.get("emphasis") or []) if str(x).strip()][:8],
        "reason": str(it.get("reason") or "").strip()[:200],
    }
    try:
        s, e = float(it.get("start_s")), float(it.get("end_s"))
        if ws - 0.5 <= s < e <= we + 0.5 and 8.0 <= e - s <= 120.0:
            out["start_s"], out["end_s"] = max(ws, s), min(we, e)
    except (TypeError, ValueError):
        pass
    return out


def score_candidates(llm, cands, cfg, batch=6):
    """Fill cand['llm'] (validated dict) and cand['llm_score'] (0..1) in place."""
    if not llm.available or not cands:
        return
    niche = NICHE_HINT.get(getattr(cfg, "niche", "gaming"), NICHE_HINT["general"])
    goal = (getattr(cfg, "prompt", "") or "").strip()
    hook_lang = getattr(cfg, "hook_language", "en")
    lang_rule = ("in the same language as the transcript" if hook_lang == "same"
                 else f"in {'English' if hook_lang == 'en' else hook_lang}")
    for b in range(0, len(cands), batch):
        chunk = cands[b:b + batch]
        items = []
        for c in chunk:
            items.append({"id": c["id"], "window": [round(c["win_start"], 1), round(c["win_end"], 1)],
                          "proposed_clip": [round(c["start"], 1), round(c["end"], 1)],
                          "audio_energy_0_10": round(c.get("audio", 0), 1), "chat_0_10": round(c.get("chat", 0), 1),
                          "laughter_0_10": round(c.get("laugh", 0), 1),
                          "transcript": _fmt_words(c.get("words") or [], c["win_start"], c["win_end"])[:1700]})
        prompt = (
            f"Source: {niche}\n"
            + (f"The user is specifically looking for: {goal}. Boost items that match; do not invent matches.\n" if goal else "")
            + "Each item is a candidate moment with a transcript (times in seconds in [brackets]) plus signal hints. "
              "Judge it as a standalone short.\n"
              "Per item return: score (0-10 overall viral potential), hook_strength, emotion, humor, story, shareability (each 0-10), "
              "complete (true if it has setup AND payoff and makes sense alone), "
              "start_s and end_s (best clip boundaries in the SAME time base as the window, at sentence edges, cutting dead "
              "intro/outro; 15-75 s unless the moment is shorter), "
              f"hook (max 8 words {lang_rule}, curiosity/shock, factually faithful to the clip, no quotes, no hashtags), "
              "title (max 70 chars), description (max 150 chars), tags (3-5 hashtags), "
              "emphasis (up to 6 transcript words worth highlighting in captions), reason (max 140 chars).\n"
              "Dead air, intros, chatting about nothing, reading alerts/ads or unclear speech score LOW (<=3).\n"
              'Return ONLY: {"items":[{"id":0,"score":7.5,"hook_strength":7,"emotion":8,"humor":3,"story":6,"shareability":7,'
              '"complete":true,"start_s":12.0,"end_s":47.5,"hook":"...","title":"...","description":"...","tags":["#a"],'
              '"emphasis":["word"],"reason":"..."}]}\n'
            f"Items: {json.dumps(items, ensure_ascii=False)}")
        data = llm.json(SYSTEM, prompt, max_tokens=900 * len(chunk) + 400)
        rows = data.get("items") if isinstance(data, dict) else (data if isinstance(data, list) else None)
        if not rows:
            continue
        by_id = {}
        for r in rows:
            try:
                by_id[int(r["id"])] = r
            except Exception:
                continue
        for c in chunk:
            r = by_id.get(int(c["id"]))
            if r:
                c["llm"] = _validate_item(r, c)
                c["llm_score"] = c["llm"]["score"] / 10.0


def mine_chunks(llm, chunks, cfg):
    """Whole-transcript mode: chunks = [{"t0","t1","text"}] -> [{"start","end","score","reason","hook","title","tags"}]."""
    if not llm.available:
        return []
    niche = NICHE_HINT.get(getattr(cfg, "niche", "gaming"), NICHE_HINT["general"])
    goal = (getattr(cfg, "prompt", "") or "").strip()
    found = []
    for ch in chunks:
        prompt = (f"Source: {niche}\n"
                  + (f"The user is specifically looking for: {goal}.\n" if goal else "")
                  + f"Transcript window {ch['t0']:.0f}s-{ch['t1']:.0f}s (times in [brackets]):\n{ch['text'][:6000]}\n\n"
                    "Pick up to 3 moments that would each make a standout short (self-contained, 20-75 s, clear payoff). "
                    "Use sentence-edge boundaries in the same time base. Skip dead air, intros, ad reads.\n"
                    'Return ONLY: {"moments":[{"start":0.0,"end":0.0,"score":0-10,"hook":"max 8 words","title":"max 70 chars",'
                    '"tags":["#a"],"reason":"max 140 chars"}]}')
        data = llm.json(SYSTEM, prompt, max_tokens=1200)
        for m in (data or {}).get("moments", []) if isinstance(data, dict) else []:
            try:
                s, e = float(m["start"]), float(m["end"])
            except Exception:
                continue
            if ch["t0"] - 1 <= s < e <= ch["t1"] + 1 and 8 <= e - s <= 120:
                found.append({"start": s, "end": e, "score": _num(m.get("score")) / 10.0,
                              "reason": str(m.get("reason") or "")[:200], "hook": str(m.get("hook") or "")[:80],
                              "title": str(m.get("title") or "")[:90], "tags": _clean_tags(m.get("tags"))})
    return found
