"""Checks the real Claude client code path against a local fake API server:
request shape (model, structured output, fallbacks) and response parsing."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from app.agent import LLM
from app.kb import Chunk

CAPTURED = {}


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        CAPTURED["body"] = json.loads(self.rfile.read(int(self.headers["content-length"])))
        CAPTURED["beta"] = self.headers.get("anthropic-beta", "")
        payload = {"answer": "It is 3,490,000 VND.", "sources": ["tours.md#x"], "needs_human": False,
                   "handoff_reason": "", "lead": {"name": "", "email": "", "phone": "", "interest": ""}}
        msg = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
               "content": [{"type": "text", "text": json.dumps(payload)}],
               "stop_reason": "end_turn", "stop_sequence": None,
               "usage": {"input_tokens": 10, "output_tokens": 10}}
        data = json.dumps(msg).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_llm_request_and_parse(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{srv.server_port}")
    out = LLM()("How much?", [], [Chunk("tours.md#x", "Da Lat", "tours.md", "Price: 3,490,000 VND")])
    srv.shutdown()
    assert out["answer"] == "It is 3,490,000 VND."
    b = CAPTURED["body"]
    assert b["model"] == "claude-opus-5-5"
    assert b["output_config"]["format"]["type"] == "json_schema"
    assert b["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in CAPTURED["beta"]
    assert "3,490,000" in b["messages"][-1]["content"]
