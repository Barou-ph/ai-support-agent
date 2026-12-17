# AI Support & Lead Agent (Claude + hybrid RAG + WhatsApp + n8n)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/barou-ph/ai-support-agent)

A customer-support agent for **web chat, WhatsApp and Telegram** that answers **only from the business's own documents** (Markdown, PDF, TXT), shows the source for every answer, **never invents prices or policies**, hands difficult conversations to a person, and logs every enquiry to **Google Sheets** with a **Telegram alert** through n8n, and pushes each new lead into **HubSpot or Airtable**.

Built as a reference project for a travel agency (sample docs for a fictional tour company), but the docs folder is the only thing that changes per client.

![chat](docs-screenshot.png)

## What it does

| Need | How it's handled |
|---|---|
| Accurate answers from my documents | Hybrid retrieval: BM25 (exact words) + Voyage embeddings (meaning, any language), merged with Reciprocal Rank Fusion. Claude answers from the retrieved excerpts only, source shown under each answer (PDFs cite the page) |
| Answer where customers already are | Same agent and guardrails on the web widget, **WhatsApp Cloud API** (signed webhooks, duplicate delivery ignored) and **Telegram** |
| Leads in my CRM, not a spreadsheet | New lead → **HubSpot** contact (upsert by email, no duplicates) and/or **Airtable** row, in the background |
| Know what it costs and how it performs | `/api/stats`: turns, hand-off rate, leads, latency, tokens and cost per conversation, which guardrails fired, per channel |
| Never invent prices, policies or promises | Every number in an answer (price, %, date, time) must appear in the excerpts the model was given, otherwise the answer is replaced by a hand-off. Fake source ids are dropped |
| Hand over to a person when unsure, upset or asked | Keyword triggers (EN + VI), "no matching document", places the docs never mention (e.g. "tours to Japan"), the model's own `needs_human` flag, and topics marked `[HANDOFF]` in the docs (e.g. group quotes) |
| Record each enquiry with contact details | Email and phone are extracted from the chat; each turn is POSTed to an n8n webhook → Google Sheets row; new leads and hand-offs → Telegram alert |
| A failed step never leaves a customer without a reply | API errors → polite hand-off reply. Webhook down → event saved to `outbox.jsonl` and re-sent later (`flush_outbox`). The reply never waits on n8n (background task). n8n nodes retry 3 times and an Error Trigger workflow alerts on any failure |
| Update documents myself | Drop `.md`, `.pdf` or `.txt` files into `docs/` (in Markdown, one `##` heading per topic). Restart. No code. Embeddings are cached, so only changed docs are re-embedded |

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env            # optional: add ANTHROPIC_API_KEY and N8N_WEBHOOK_URL
uvicorn app.main:app --reload   # open http://localhost:8000
```

Or with Docker: `docker build -t support-agent . && docker run -p 8000:8000 --env-file .env support-agent`. On Render, the button at the top reads `render.yaml` and asks for the keys.

No API key? It runs in **demo mode** (extractive answers, zero cost) so the flow can be shown anywhere. With a key it uses Claude (`claude-opus-5-5` by default, `CLAUDE_MODEL` to change, structured JSON output, server-side refusal fallback).

## Channels

**WhatsApp (Cloud API):** in Meta's app dashboard, set the webhook to `https://<your-host>/webhooks/whatsapp` with your `WHATSAPP_VERIFY_TOKEN`, subscribe to `messages`, and set `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID` and `WHATSAPP_APP_SECRET` (used to verify every request's signature).

**Telegram:** create a bot with @BotFather, set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_SECRET`, then `python -m scripts.set_telegram_webhook https://<your-host>`.

## CRM

Set `HUBSPOT_TOKEN` (private app, `crm.objects.contacts.write`) and/or `AIRTABLE_TOKEN` + `AIRTABLE_BASE_ID` (table `Leads` with Name, Email, Phone, Interest, Channel, Notes). A CRM outage never blocks a reply; it shows up as `crm_errors` in `/api/stats`.

## n8n

Import `n8n/support-agent-log-and-alert.json` and `n8n/error-alert.json`, connect Google Sheets and Telegram credentials, paste your Sheet URL and chat id, and set the error workflow in the main workflow's settings.

```
Webhook → Take request body → Log to Google Sheets → Needs a person? ─ yes → Telegram alert
                                                                   └ no  → (done)
```

Both workflows were imported into n8n and the routing was executed with test data: a hand-off item reaches the alert, a normal question doesn't.

## Tests and evals

```bash
pytest -q                 # 24 tests: retrieval (BM25, hybrid, PDF), guardrails, lead capture, webhook failure,
                          # WhatsApp/Telegram webhooks and signatures, HubSpot/Airtable requests, API, Claude request shape
python -m scripts.eval    # 16 real customer questions: right source? right hand-off decision? key fact present?
```

Eval result in demo mode: **16/16**. Run it again with your API key after editing the docs; every new client gets their own `evals/cases.json` from their real inbox.

## Project layout

```
app/kb.py        knowledge base: Markdown/PDF/TXT → chunks → BM25 + vector search, fused (RRF)
app/agent.py     guardrails, Claude call, demo mode, lead extraction
app/notify.py    n8n webhook with retries + local outbox
app/main.py      FastAPI: /api/chat, /api/stats, /health, WhatsApp + Telegram webhooks, chat UI
app/channels.py  WhatsApp Cloud API and Telegram: parse, verify, send
app/crm.py       HubSpot upsert, Airtable create
app/static/      mobile-friendly web chat (single HTML file, embeddable)
n8n/             Sheets + Telegram workflow, error alert workflow
evals/ scripts/  eval cases and runner
```

## Production notes

- Sessions are in memory; use Redis or a database for multi-instance deploys.
- The vector index is an in-memory matrix cached on disk, fine up to tens of thousands of chunks. Past that, store the same vectors in pgvector or Qdrant; the agent and guardrails don't change.
- WhatsApp duplicate-delivery ids are kept in memory; use Redis with a TTL when running more than one instance.
- Deploy: `Dockerfile` for any container host (Render via `render.yaml`, Railway, Fly.io, a VPS). One process, no GPU.
