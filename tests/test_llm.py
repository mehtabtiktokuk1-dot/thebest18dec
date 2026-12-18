import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import pytest
from streamclip import llm as L
from streamclip.config import build_config


def test_parse_json_loose():
    assert L.parse_json_loose('```json\n{"a": 1,}\n```') == {"a": 1}
    assert L.parse_json_loose('Sure! Here you go: {"a": {"b": [1,2]}} hope it helps') == {"a": {"b": [1, 2]}}
    assert L.parse_json_loose('{"s": "has } brace"}') == {"s": "has } brace"}
    assert L.parse_json_loose("no json here") is None and L.parse_json_loose(None) is None


def test_provider_autodetect():
    cfg = build_config([], env={})
    assert not L.LLM.from_config(cfg, env={}).available
    assert L.LLM.from_config(cfg, env={"GEMINI_API_KEY": "k"}).provider == "gemini"
    assert L.LLM.from_config(cfg, env={"COHERE_API_KEY": "k", "GROQ_API_KEY": "g"}).provider == "cohere"
    assert L.LLM.from_config(cfg, env={"ANTHROPIC_API_KEY": "k"}).model == "claude-haiku-5-5"
    c = build_config(["--llm", "none"], env={})
    assert not L.LLM.from_config(c, env={"COHERE_API_KEY": "k"}).available
    c = build_config(["--llm", "groq", "--llm-model", "x"], env={})
    l = L.LLM.from_config(c, env={"GROQ_API_KEY": "k"})
    assert (l.provider, l.model) == ("groq", "x")
    assert L.LLM.from_config(cfg, env={"LLM_BASE_URL": "http://h/v1", "LLM_MODEL": "m"}).provider == "custom"


class _H(BaseHTTPRequestHandler):
    calls = []
    fail_first = {"n": 0}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _H.calls.append((self.path, body))
        if self.path.endswith("/chat/completions") and _H.fail_first["n"] < 1:
            _H.fail_first["n"] += 1
            self.send_response(429); self.end_headers(); return
        items = {"items": [{"id": 0, "score": 9.2, "hook_strength": 8, "emotion": 9, "humor": 2, "story": 7,
                            "shareability": 8, "complete": True, "start_s": 102.0, "end_s": 140.0,
                            "hook": "HE JUST DID WHAT?! WOW YES REALLY OK", "title": "Insane clutch", "tags": ["clutch", "#gg"],
                            "emphasis": ["Insane", "clutch"], "reason": "great"},
                           {"id": 1, "score": 99, "start_s": 5.0, "end_s": 6.0}]}
        text = "```json\n" + json.dumps(items) + "\n```"
        if self.path == "/v1/messages":
            out = {"content": [{"type": "text", "text": text}]}
        elif self.path == "/v2/chat":
            out = {"message": {"content": [{"text": text}]}}
        else:
            out = {"choices": [{"message": {"content": text}}]}
        raw = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

    def log_message(self, *a): pass


@pytest.fixture()
def server():
    srv = HTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _H.calls.clear(); _H.fail_first["n"] = 0
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def _cands():
    mk = lambda i: {"id": i, "win_start": 100.0, "win_end": 160.0, "start": 110.0, "end": 150.0, "peak": 130.0,
                    "audio": 7, "chat": 3, "laugh": 0, "words": [{"w": "hello", "s": 101.0, "e": 101.4}]}
    return [mk(0), mk(1)]


def test_score_candidates_openai_compat_with_retry_and_validation(server, monkeypatch):
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    cfg = build_config(["--niche", "gaming", "--prompt", "clutch plays"], env={})
    llm = L.LLM("custom", "m", "k", server)
    cs = _cands()
    L.score_candidates(llm, cs, cfg)
    assert any(c[1].get("response_format") for c in _H.calls)
    assert "clutch plays" in _H.calls[-1][1]["messages"][1]["content"]
    a = cs[0]["llm"]
    assert abs(cs[0]["llm_score"] - 0.92) < 1e-6
    assert a["start_s"] == 102.0 and a["end_s"] == 140.0
    assert len(a["hook"].split()) <= 10 and a["tags"][0] == "#clutch"
    b = cs[1]["llm"]
    assert b["score"] == 10.0 and "start_s" not in b                    # score clamped, bad range rejected


def test_anthropic_and_cohere_paths(server, monkeypatch):
    import requests
    real = requests.post
    monkeypatch.setattr(requests, "post", lambda url, **kw: real(url.replace("https://api.anthropic.com", server).replace("https://api.cohere.com", server), **kw))
    cfg = build_config([], env={})
    for prov in ("anthropic", "cohere"):
        cs = _cands()
        L.score_candidates(L.LLM(prov, "m", "k"), cs, cfg)
        assert cs[0]["llm_score"] > 0.9, prov


def test_unavailable_llm_is_noop():
    cs = _cands()
    L.score_candidates(L.LLM(), cs, build_config([], env={}))
    assert "llm" not in cs[0]
    assert L.mine_chunks(L.LLM(), [{"t0": 0, "t1": 60, "text": "x"}], build_config([], env={})) == []
