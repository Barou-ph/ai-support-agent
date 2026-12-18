"""FastAPI app: web chat, WhatsApp and Telegram webhooks, live stats.

Every channel goes through `handle_turn`, so guardrails, lead capture, the n8n log and
the CRM push behave the same wherever the customer writes from.
"""
from __future__ import annotations

import os
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import channels
from .agent import Lead, SupportAgent
from .crm import push_lead
from .kb import KnowledgeBase
from .notify import send_event

ROOT = Path(__file__).resolve().parent.parent
kb = KnowledgeBase.from_dir(os.getenv("DOCS_DIR", ROOT / "docs"))
agent = SupportAgent(kb)
SESSIONS: dict[str, dict] = {}  # in-memory; use Redis/DB when running more than one instance
SEEN_MESSAGE_IDS: set[str] = set()  # WhatsApp may deliver the same message twice

# USD per million tokens, for the cost line in /api/stats. Set to your model's price.
PRICE_IN = float(os.getenv("PRICE_IN_PER_MTOK", "0") or 0)
PRICE_OUT = float(os.getenv("PRICE_OUT_PER_MTOK", "0") or 0)
STATS = {"turns": 0, "handoffs": 0, "leads": 0, "input_tokens": 0, "output_tokens": 0,
         "latency_ms_total": 0.0, "by_channel": Counter(), "by_guardrail": Counter(), "crm_errors": 0}

GREETING = os.getenv("GREETING", "Hi! Ask me anything about our tours, prices or policies.")

app = FastAPI(title="AI Support & Lead Agent")


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


def _push_lead_and_log(lead: dict, note: str, channel: str) -> None:
    results = push_lead(lead, note, channel)
    if any(str(v).startswith("error") for v in results.values()):
        STATS["crm_errors"] += 1


def handle_turn(sid: str, message: str, channel: str, background: BackgroundTasks) -> dict:
    s = SESSIONS.setdefault(sid, {"history": [], "lead": Lead(), "notified_lead": False})
    started = time.perf_counter()
    reply = agent.reply(message, s["history"], s["lead"])
    latency_ms = (time.perf_counter() - started) * 1000
    s["history"] += [{"role": "user", "content": message},
                     {"role": "assistant", "content": reply.answer}]

    new_lead = s["lead"].has_contact and not s["notified_lead"]
    if new_lead:
        s["notified_lead"] = True
        background.add_task(_push_lead_and_log, dict(reply.lead), message, channel)

    STATS["turns"] += 1
    STATS["handoffs"] += reply.handoff
    STATS["leads"] += new_lead
    STATS["input_tokens"] += reply.usage.get("input_tokens", 0)
    STATS["output_tokens"] += reply.usage.get("output_tokens", 0)
    STATS["latency_ms_total"] += latency_ms
    STATS["by_channel"][channel] += 1
    if reply.guardrail:
        STATS["by_guardrail"][reply.guardrail] += 1

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": sid,
        "channel": channel,
        "question": message,
        "answer": reply.answer,
        "sources": ", ".join(reply.sources),
        "handoff": reply.handoff,
        "handoff_reason": reply.handoff_reason,
        "guardrail": reply.guardrail,
        "new_lead": new_lead,
        "latency_ms": round(latency_ms),
        **{f"lead_{k}": v for k, v in reply.lead.items()},
    }
    background.add_task(send_event, event)  # the reply never waits on n8n
    return {"session_id": sid, **reply.to_dict()}


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/health")
def health():
    return {"ok": True, "chunks": len(kb.chunks), "retrieval": kb.mode, "mode": type(agent.llm).__name__}


@app.post("/api/chat")
def chat(body: ChatIn, background: BackgroundTasks):
    return handle_turn(body.session_id or uuid.uuid4().hex[:12], body.message, "web", background)


@app.get("/api/stats")
def stats():
    turns = STATS["turns"] or 1
    cost = STATS["input_tokens"] / 1e6 * PRICE_IN + STATS["output_tokens"] / 1e6 * PRICE_OUT
    return {
        "turns": STATS["turns"],
        "handoff_rate": round(STATS["handoffs"] / turns, 3),
        "leads": STATS["leads"],
        "avg_latency_ms": round(STATS["latency_ms_total"] / turns),
        "tokens": {"input": STATS["input_tokens"], "output": STATS["output_tokens"]},
        "cost_usd": round(cost, 4),
        "cost_per_turn_usd": round(cost / turns, 5),
        "by_channel": dict(STATS["by_channel"]),
        "guardrails_fired": dict(STATS["by_guardrail"]),
        "crm_errors": STATS["crm_errors"],
    }


# ---------- WhatsApp ----------

@app.get("/webhooks/whatsapp")
def whatsapp_verify(request: Request):
    q = request.query_params
    if q.get("hub.mode") == "subscribe" and q.get("hub.verify_token") == os.getenv("WHATSAPP_VERIFY_TOKEN"):
        return PlainTextResponse(q.get("hub.challenge", ""))
    raise HTTPException(403, "verify token mismatch")


@app.post("/webhooks/whatsapp")
async def whatsapp_incoming(request: Request, background: BackgroundTasks):
    raw = await request.body()
    if not channels.whatsapp_signature_ok(raw, request.headers.get("x-hub-signature-256"),
                                          os.getenv("WHATSAPP_APP_SECRET")):
        raise HTTPException(401, "bad signature")
    for sender, msg_id, text in channels.whatsapp_text_messages(await request.json()):
        if msg_id and msg_id in SEEN_MESSAGE_IDS:
            continue
        SEEN_MESSAGE_IDS.add(msg_id)
        r = handle_turn(f"wa:{sender}", text, "whatsapp", background)
        background.add_task(channels.whatsapp_send, sender,
                            channels.format_for_chat_app(r["answer"], r["sources"], r["handoff"]))
    return {"ok": True}  # always 200 quickly, or Meta retries


# ---------- Telegram ----------

@app.post("/webhooks/telegram")
async def telegram_incoming(request: Request, background: BackgroundTasks):
    secret = os.getenv("TELEGRAM_SECRET")
    if secret and request.headers.get("x-telegram-bot-api-secret-token") != secret:
        raise HTTPException(401, "bad secret")
    msg = channels.telegram_text_message(await request.json())
    if msg:
        chat_id, text = msg
        if text.strip() == "/start":
            background.add_task(channels.telegram_send, chat_id, GREETING)
            return {"ok": True}
        r = handle_turn(f"tg:{chat_id}", text, "telegram", background)
        background.add_task(channels.telegram_send, chat_id,
                            channels.format_for_chat_app(r["answer"], r["sources"], r["handoff"]))
    return {"ok": True}
