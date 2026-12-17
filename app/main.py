"""FastAPI app: web chat UI + /api/chat endpoint."""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import Lead, SupportAgent
from .kb import KnowledgeBase
from .notify import send_event

ROOT = Path(__file__).resolve().parent.parent
kb = KnowledgeBase.from_dir(os.getenv("DOCS_DIR", ROOT / "docs"))
agent = SupportAgent(kb)
SESSIONS: dict[str, dict] = {}  # in-memory; use Redis/DB in production

app = FastAPI(title="AI Support & Lead Agent")


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/health")
def health():
    return {"ok": True, "chunks": len(kb.chunks), "mode": type(agent.llm).__name__}


@app.post("/api/chat")
def chat(body: ChatIn, background: BackgroundTasks):
    sid = body.session_id or uuid.uuid4().hex[:12]
    s = SESSIONS.setdefault(sid, {"history": [], "lead": Lead(), "notified_lead": False})
    reply = agent.reply(body.message, s["history"], s["lead"])
    s["history"] += [{"role": "user", "content": body.message},
                     {"role": "assistant", "content": reply.answer}]

    new_lead = s["lead"].has_contact and not s["notified_lead"]
    if new_lead:
        s["notified_lead"] = True
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": sid,
        "question": body.message,
        "answer": reply.answer,
        "sources": ", ".join(reply.sources),
        "handoff": reply.handoff,
        "handoff_reason": reply.handoff_reason,
        "guardrail": reply.guardrail,
        "new_lead": new_lead,
        **{f"lead_{k}": v for k, v in reply.lead.items()},
    }
    background.add_task(send_event, event)  # the reply never waits on n8n
    return {"session_id": sid, **reply.to_dict()}
