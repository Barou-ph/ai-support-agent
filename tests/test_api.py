import json

from fastapi.testclient import TestClient

import app.notify as notify


def test_chat_endpoint_and_outbox(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "1")
    monkeypatch.setattr(notify, "OUTBOX", tmp_path / "outbox.jsonl")
    monkeypatch.setenv("N8N_WEBHOOK_URL", "http://127.0.0.1:9/down")  # nothing listens here
    monkeypatch.setattr(notify.time, "sleep", lambda s: None)
    from app.main import app

    c = TestClient(app)
    assert c.get("/health").json()["ok"]
    r = c.post("/api/chat", json={"message": "What is the cancellation policy?"}).json()
    assert r["answer"] and r["sources"] and r["session_id"]
    r2 = c.post("/api/chat", json={"message": "Call me on 0903123456 please", "session_id": r["session_id"]}).json()
    assert r2["handoff"]

    lines = [json.loads(l) for l in (tmp_path / "outbox.jsonl").read_text().splitlines()]
    assert len(lines) == 2                      # webhook down -> both events kept
    assert lines[1]["event"]["new_lead"] is True
    assert lines[1]["event"]["lead_phone"] == "0903123456"


def test_webhook_success(monkeypatch, tmp_path):
    monkeypatch.setattr(notify, "OUTBOX", tmp_path / "o.jsonl")
    sent = []

    class R:
        status_code = 200
    monkeypatch.setattr(notify.httpx, "post", lambda url, json, timeout: sent.append(json) or R())
    assert notify.send_event({"a": 1}, url="http://x")
    assert sent == [{"a": 1}] and not (tmp_path / "o.jsonl").exists()
