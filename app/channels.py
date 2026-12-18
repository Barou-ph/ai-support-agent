"""Messaging channels: the same agent answers on WhatsApp and Telegram.

WhatsApp Cloud API (Meta):
  WHATSAPP_TOKEN            system user access token
  WHATSAPP_PHONE_NUMBER_ID  the business number's id
  WHATSAPP_VERIFY_TOKEN     any string; paste the same one in the Meta webhook settings
  WHATSAPP_APP_SECRET       app secret, used to check the X-Hub-Signature-256 header
  Webhook URL: https://<your-host>/webhooks/whatsapp

Telegram (free, good for live demos):
  TELEGRAM_BOT_TOKEN        from @BotFather
  TELEGRAM_SECRET           any string; sent back by Telegram in a header so fake calls are rejected
  Register once: python -m scripts.set_telegram_webhook https://<your-host>
"""
from __future__ import annotations

import hashlib
import hmac
import os

import httpx

GRAPH_VERSION = os.getenv("WHATSAPP_GRAPH_VERSION", "v27.0")


# ---------- WhatsApp ----------

def whatsapp_signature_ok(raw_body: bytes, header: str | None, app_secret: str | None) -> bool:
    if not app_secret:  # not configured: accept (local testing); set it in production
        return True
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


def whatsapp_text_messages(payload: dict) -> list[tuple[str, str, str]]:
    """(sender wa_id, message id, text) for every incoming text message in a webhook payload.
    Status updates (sent/delivered/read) and media are skipped."""
    out = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for m in value.get("messages", []):
                if m.get("type") == "text":
                    out.append((m["from"], m.get("id", ""), m["text"]["body"]))
    return out


def whatsapp_send(to: str, text: str, client: httpx.Client | None = None) -> None:
    c = client or httpx.Client(timeout=10)
    r = c.post(
        f"https://graph.facebook.com/{GRAPH_VERSION}/{os.environ['WHATSAPP_PHONE_NUMBER_ID']}/messages",
        headers={"Authorization": f"Bearer {os.environ['WHATSAPP_TOKEN']}"},
        json={"messaging_product": "whatsapp", "recipient_type": "individual", "to": to,
              "type": "text", "text": {"preview_url": False, "body": text[:4096]}},
    )
    r.raise_for_status()


# ---------- Telegram ----------

def telegram_text_message(update: dict) -> tuple[str, str] | None:
    """(chat id, text) for a text message update, else None."""
    msg = update.get("message") or update.get("edited_message") or {}
    if "text" not in msg:
        return None
    return str(msg["chat"]["id"]), msg["text"]


def telegram_send(chat_id: str, text: str, client: httpx.Client | None = None) -> None:
    c = client or httpx.Client(timeout=10)
    r = c.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendMessage",
               json={"chat_id": chat_id, "text": text[:4096]})
    r.raise_for_status()


def format_for_chat_app(answer: str, sources: list[str], handoff: bool) -> str:
    """Plain-text reply for WhatsApp/Telegram: answer + where it came from."""
    text = answer
    if sources:
        text += "\n\nSource: " + ", ".join(s.split("#")[0] for s in dict.fromkeys(sources))
    return text
