"""Sends each conversation turn to an n8n webhook (Google Sheets log + alerts).

If the webhook is down, the event is written to a local outbox file and retried later,
so a lead is never lost and the customer still gets a reply.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx

OUTBOX = Path(os.getenv("OUTBOX_PATH", "outbox.jsonl"))


def send_event(event: dict, url: str | None = None, retries: int = 2, timeout: float = 5.0) -> bool:
    url = url if url is not None else os.getenv("N8N_WEBHOOK_URL", "")
    if not url:
        _to_outbox(event, "no webhook configured")
        return False
    last_error = ""
    for attempt in range(retries + 1):
        try:
            r = httpx.post(url, json=event, timeout=timeout)
            if r.status_code < 300:
                return True
            last_error = f"HTTP {r.status_code}"
        except httpx.HTTPError as exc:
            last_error = type(exc).__name__
        time.sleep(0.5 * (attempt + 1))
    _to_outbox(event, last_error)
    return False


def _to_outbox(event: dict, error: str) -> None:
    with OUTBOX.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"error": error, "event": event}, ensure_ascii=False) + "\n")


def flush_outbox(url: str | None = None) -> tuple[int, int]:
    """Re-send queued events. Returns (sent, still_queued)."""
    if not OUTBOX.exists():
        return 0, 0
    items = [json.loads(l) for l in OUTBOX.read_text(encoding="utf-8").splitlines() if l.strip()]
    OUTBOX.unlink()
    sent = sum(send_event(i["event"], url=url, retries=0) for i in items)
    return sent, len(items) - sent
