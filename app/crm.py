"""Pushes a new lead straight into the client's CRM, next to the n8n log.

Set one (or both):
- HUBSPOT_TOKEN                 private app token with crm.objects.contacts.write
- AIRTABLE_TOKEN, AIRTABLE_BASE_ID, AIRTABLE_TABLE (default "Leads")

A CRM error never reaches the customer: it is returned to the caller, which logs it,
and the lead is still in the n8n/Sheets log and the outbox.
"""
from __future__ import annotations

import os

import httpx

HUBSPOT = "https://api.hubapi.com"
AIRTABLE = "https://api.airtable.com/v0"


def _split_name(name: str) -> tuple[str, str]:
    first, _, last = name.strip().partition(" ")
    return first, last


def hubspot_upsert(lead: dict, token: str, note: str = "", client: httpx.Client | None = None) -> str:
    """Create or update a contact. With an email it upserts on email (no duplicates);
    phone-only leads are created as new contacts."""
    c = client or httpx.Client(timeout=10)
    first, last = _split_name(lead.get("name", ""))
    props = {k: v for k, v in {
        "email": lead.get("email", ""), "phone": lead.get("phone", ""),
        "firstname": first, "lastname": last,
        "message": "; ".join(x for x in (lead.get("interest", ""), note) if x),
        "hs_lead_status": "NEW",
    }.items() if v}
    headers = {"Authorization": f"Bearer {token}"}
    if lead.get("email"):
        r = c.post(f"{HUBSPOT}/crm/v3/objects/contacts/batch/upsert", headers=headers, json={
            "inputs": [{"idProperty": "email", "id": lead["email"], "properties": props}]})
        r.raise_for_status()
        return r.json()["results"][0]["id"]
    r = c.post(f"{HUBSPOT}/crm/v3/objects/contacts", headers=headers, json={"properties": props})
    r.raise_for_status()
    return r.json()["id"]


def airtable_create(lead: dict, token: str, base: str, table: str, note: str = "",
                    channel: str = "", client: httpx.Client | None = None) -> str:
    c = client or httpx.Client(timeout=10)
    fields = {"Name": lead.get("name", ""), "Email": lead.get("email", ""), "Phone": lead.get("phone", ""),
              "Interest": lead.get("interest", ""), "Channel": channel, "Notes": note}
    r = c.post(f"{AIRTABLE}/{base}/{table}", headers={"Authorization": f"Bearer {token}"},
               json={"records": [{"fields": {k: v for k, v in fields.items() if v}}], "typecast": True})
    r.raise_for_status()
    return r.json()["records"][0]["id"]


def push_lead(lead: dict, note: str = "", channel: str = "") -> dict:
    """Send the lead to every configured CRM. Returns {"hubspot": id | "error: ...", ...}."""
    results = {}
    if token := os.getenv("HUBSPOT_TOKEN"):
        try:
            results["hubspot"] = hubspot_upsert(lead, token, note)
        except Exception as exc:  # noqa: BLE001 - reported, never raised to the chat
            results["hubspot"] = f"error: {type(exc).__name__}"
    if (token := os.getenv("AIRTABLE_TOKEN")) and (base := os.getenv("AIRTABLE_BASE_ID")):
        try:
            results["airtable"] = airtable_create(lead, token, base, os.getenv("AIRTABLE_TABLE", "Leads"),
                                                  note, channel)
        except Exception as exc:  # noqa: BLE001
            results["airtable"] = f"error: {type(exc).__name__}"
    return results
