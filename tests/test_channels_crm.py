import hashlib
import hmac
import json

import httpx
from fastapi.testclient import TestClient

import app.notify as notify
from app import channels, crm


def _client(monkeypatch, tmp_path):
    monkeypatch.setenv("DEMO_MODE", "1")
    monkeypatch.setattr(notify, "OUTBOX", tmp_path / "outbox.jsonl")
    monkeypatch.setenv("N8N_WEBHOOK_URL", "")
    from app import main
    return main, TestClient(main.app)


def _wa_payload(text, sender="84903123456", mid="wamid.1"):
    return {"object": "whatsapp_business_account", "entry": [{"changes": [{"value": {
        "messaging_product": "whatsapp",
        "messages": [{"from": sender, "id": mid, "type": "text", "text": {"body": text}}]}}]}]}


def test_whatsapp_verify_handshake(monkeypatch, tmp_path):
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "abc")
    _, c = _client(monkeypatch, tmp_path)
    ok = c.get("/webhooks/whatsapp", params={"hub.mode": "subscribe", "hub.verify_token": "abc", "hub.challenge": "42"})
    assert ok.status_code == 200 and ok.text == "42"
    assert c.get("/webhooks/whatsapp", params={"hub.mode": "subscribe", "hub.verify_token": "x"}).status_code == 403


def test_whatsapp_message_is_answered_and_signed(monkeypatch, tmp_path):
    main, c = _client(monkeypatch, tmp_path)
    monkeypatch.setenv("WHATSAPP_APP_SECRET", "s3cret")
    sent = []
    monkeypatch.setattr(channels, "whatsapp_send", lambda to, text: sent.append((to, text)))
    body = json.dumps(_wa_payload("What is the cancellation policy?")).encode()
    sig = "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()

    assert c.post("/webhooks/whatsapp", content=body, headers={"x-hub-signature-256": "sha256=bad"}).status_code == 401
    r = c.post("/webhooks/whatsapp", content=body,
               headers={"x-hub-signature-256": sig, "content-type": "application/json"})
    assert r.status_code == 200
    assert sent and sent[0][0] == "84903123456" and "Source: policies.md" in sent[0][1]
    # same message id delivered again -> not answered twice
    c.post("/webhooks/whatsapp", content=body, headers={"x-hub-signature-256": sig, "content-type": "application/json"})
    assert len(sent) == 1
    assert main.STATS["by_channel"]["whatsapp"] >= 1


def test_telegram_message_and_secret(monkeypatch, tmp_path):
    _, c = _client(monkeypatch, tmp_path)
    monkeypatch.setenv("TELEGRAM_SECRET", "t0k")
    sent = []
    monkeypatch.setattr(channels, "telegram_send", lambda chat, text: sent.append((chat, text)))
    upd = {"update_id": 1, "message": {"chat": {"id": 777}, "text": "Do you have vegetarian food?"}}
    assert c.post("/webhooks/telegram", json=upd).status_code == 401
    assert c.post("/webhooks/telegram", json=upd, headers={"x-telegram-bot-api-secret-token": "t0k"}).status_code == 200
    assert sent[0][0] == "777" and sent[0][1]


def test_new_lead_goes_to_crm_once(monkeypatch, tmp_path):
    main, c = _client(monkeypatch, tmp_path)
    pushed = []
    monkeypatch.setattr(main, "push_lead", lambda lead, note, channel: pushed.append((lead, channel)) or {})
    r = c.post("/api/chat", json={"message": "Please call me, my email is lan@example.com"}).json()
    c.post("/api/chat", json={"message": "thanks", "session_id": r["session_id"]})
    assert len(pushed) == 1 and pushed[0][0]["email"] == "lan@example.com" and pushed[0][1] == "web"
    stats = c.get("/api/stats").json()
    assert stats["leads"] >= 1 and "handoff_trigger" in stats["guardrails_fired"]


def test_hubspot_upsert_by_email_and_create_by_phone():
    calls = []

    def handler(req: httpx.Request):
        calls.append((req.url.path, json.loads(req.content), req.headers["authorization"]))
        if req.url.path.endswith("/batch/upsert"):
            return httpx.Response(200, json={"results": [{"id": "101"}]})
        return httpx.Response(201, json={"id": "102"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert crm.hubspot_upsert({"name": "Lan Nguyen", "email": "lan@x.com"}, "tok", client=client) == "101"
    assert crm.hubspot_upsert({"phone": "0903123456"}, "tok", client=client) == "102"
    path, body, auth = calls[0]
    assert path == "/crm/v3/objects/contacts/batch/upsert" and auth == "Bearer tok"
    assert body["inputs"][0]["idProperty"] == "email"
    assert body["inputs"][0]["properties"]["firstname"] == "Lan"
    assert calls[1][0] == "/crm/v3/objects/contacts" and calls[1][1]["properties"]["phone"] == "0903123456"


def test_airtable_and_errors_never_raise(monkeypatch):
    def handler(req):
        body = json.loads(req.content)
        assert req.url.path == "/v0/appX/Leads" and body["typecast"] is True
        return httpx.Response(200, json={"records": [{"id": "rec1"}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert crm.airtable_create({"name": "Lan", "phone": "09"}, "tok", "appX", "Leads", client=client) == "rec1"

    monkeypatch.setenv("HUBSPOT_TOKEN", "tok")
    monkeypatch.setattr(crm, "hubspot_upsert", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("down")))
    assert crm.push_lead({"email": "a@b.co"}) == {"hubspot": "error: ConnectError"}
