# AI Support & Lead Agent (Claude + RAG + n8n)

A customer-support chat agent that answers **only from the business's own documents**, shows the source for every answer, **never invents prices or policies**, hands difficult conversations to a person, and logs every enquiry with contact details to **Google Sheets** with a **Telegram alert** through n8n.

Built as a reference project for a travel agency (sample docs for a fictional tour company), but the docs folder is the only thing that changes per client.

![chat](docs-screenshot.png)

## What it does

| Need | How it's handled |
|---|---|
| Accurate answers from my documents | BM25 retrieval over Markdown docs, Claude answers from the retrieved excerpts only, source shown under each answer |
| Never invent prices, policies or promises | Every number in an answer (price, %, date, time) must appear in the excerpts the model was given, otherwise the answer is replaced by a hand-off. Fake source ids are dropped |
| Hand over to a person when unsure, upset or asked | Keyword triggers (EN + VI), "no matching document", places the docs never mention (e.g. "tours to Japan"), the model's own `needs_human` flag, and topics marked `[HANDOFF]` in the docs (e.g. group quotes) |
| Record each enquiry with contact details | Email and phone are extracted from the chat; each turn is POSTed to an n8n webhook → Google Sheets row; new leads and hand-offs → Telegram alert |
| A failed step never leaves a customer without a reply | API errors → polite hand-off reply. Webhook down → event saved to `outbox.jsonl` and re-sent later (`flush_outbox`). The reply never waits on n8n (background task). n8n nodes retry 3 times and an Error Trigger workflow alerts on any failure |
| Update documents myself | Edit or add `.md` files in `docs/` (one `##` heading per topic). Restart. No code |

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env            # optional: add ANTHROPIC_API_KEY and N8N_WEBHOOK_URL
uvicorn app.main:app --reload   # open http://localhost:8000
```

No API key? It runs in **demo mode** (extractive answers, zero cost) so the flow can be shown anywhere. With a key it uses Claude (`claude-opus-5-5` by default, `CLAUDE_MODEL` to change, structured JSON output, server-side refusal fallback).

## n8n

Import `n8n/support-agent-log-and-alert.json` and `n8n/error-alert.json`, connect Google Sheets and Telegram credentials, paste your Sheet URL and chat id, and set the error workflow in the main workflow's settings.

```
Webhook → Take request body → Log to Google Sheets → Needs a person? ─ yes → Telegram alert
                                                                   └ no  → (done)
```

Both workflows were imported into n8n and the routing was executed with test data: a hand-off item reaches the alert, a normal question doesn't.

## Tests and evals

```bash
pytest -q                 # 15 tests: retrieval, guardrails, lead capture, webhook failure, API, Claude request shape
python -m scripts.eval    # 16 real customer questions: right source? right hand-off decision? key fact present?
```

Eval result in demo mode: **16/16**. Run it again with your API key after editing the docs; every new client gets their own `evals/cases.json` from their real inbox.

## Project layout

```
app/kb.py        knowledge base: Markdown → chunks → BM25 search (+ synonym expansion)
app/agent.py     guardrails, Claude call, demo mode, lead extraction
app/notify.py    n8n webhook with retries + local outbox
app/main.py      FastAPI: /api/chat, /health, chat UI
app/static/      mobile-friendly web chat (single HTML file, embeddable)
n8n/             Sheets + Telegram workflow, error alert workflow
evals/ scripts/  eval cases and runner
```

## Production notes

- Sessions are in memory; use Redis or a database for multi-instance deploys.
- For hundreds of pages of docs, swap `KnowledgeBase.search` for a vector store; the agent and guardrails don't change.
- Deploy: any container host (Railway, Render, Fly.io, a VPS). One process, no GPU.
