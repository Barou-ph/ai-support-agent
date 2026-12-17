"""Support agent: answers only from the knowledge base, cites sources, hands over to a human.

Guardrails, in order:
1. Hand-off triggers in the user's message (asks for a person, angry, refund...) skip the model.
2. No relevant document found -> hand off instead of guessing.
3. The model must answer from the given excerpts and can set needs_human itself.
4. Every number in the answer (prices, %, dates, times) must appear in the excerpts it was given.
   If not, the answer is replaced by a hand-off. This is what stops invented prices.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, asdict

from .kb import Chunk, KnowledgeBase, tokenize

HANDOFF_PATTERNS = [
    r"\b(human|real person|agent|staff|manager|someone|call me|speak to|talk to)\b",
    r"\b(refund|complain\w*|lawyer|scam|terrible|worst|angry|unacceptable|ridiculous)\b",
    r"\b(nhân viên|người thật|hoàn tiền|khiếu nại|gọi lại)\b",
]
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?:\+?\d[\s.-]?){9,13}\d")
HANDOFF_MARK = "[HANDOFF]"  # put this in a doc section to always route that topic to a person
NUMBER_RE = re.compile(r"\d[\d,.]*\d|\d")

HANDOFF_REPLY = (
    "I want to make sure you get the right answer, so I'm passing this to one of our "
    "consultants. Could you leave your name and phone number or email? They'll contact "
    "you within office hours (8 AM - 6 PM, Mon-Sat)."
)

SYSTEM_PROMPT = """You are the customer support assistant of a travel company.
Answer ONLY with facts found in the <excerpts> you are given. Keep answers short (max 4 sentences), friendly, in the customer's language.
Never invent or estimate prices, discounts, dates, policies or promises. If the excerpts do not fully answer the question, set needs_human to true and say a consultant will follow up.
Set needs_human to true as well when the customer wants to book, asks for a group or custom quote, is upset, or asks for something only staff can do (refunds, changes to an existing booking).
List in sources the ids of the excerpts you used.
If the customer gives their name, email, phone or what they want to book, fill the lead fields; otherwise leave them empty strings."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "string"}},
        "needs_human": {"type": "boolean"},
        "handoff_reason": {"type": "string"},
        "lead": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "email": {"type": "string"},
                "phone": {"type": "string"},
                "interest": {"type": "string"},
            },
            "required": ["name", "email", "phone", "interest"],
            "additionalProperties": False,
        },
    },
    "required": ["answer", "sources", "needs_human", "handoff_reason", "lead"],
    "additionalProperties": False,
}


@dataclass
class Lead:
    name: str = ""
    email: str = ""
    phone: str = ""
    interest: str = ""

    def merge(self, other: dict) -> None:
        for k in ("name", "email", "phone", "interest"):
            v = (other.get(k) or "").strip()
            if v:
                setattr(self, k, v)

    @property
    def has_contact(self) -> bool:
        return bool(self.email or self.phone)


@dataclass
class Reply:
    answer: str
    sources: list[str]
    handoff: bool
    handoff_reason: str = ""
    guardrail: str = ""          # which guardrail fired, for logs and evals
    lead: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)   # tokens used by the model call, for cost tracking

    def to_dict(self) -> dict:
        return asdict(self)


def _numbers(text: str) -> set[str]:
    return {re.sub(r"[,.]", "", n) for n in NUMBER_RE.findall(text)}


def unsupported_numbers(answer: str, context: str) -> set[str]:
    """Numbers in the answer that do not appear anywhere in the context."""
    return _numbers(answer) - _numbers(context)


def wants_human(message: str) -> bool:
    return any(re.search(p, message, re.IGNORECASE) for p in HANDOFF_PATTERNS)


def extract_contact(message: str) -> dict:
    out = {}
    if m := EMAIL_RE.search(message):
        out["email"] = m.group(0)
    if m := PHONE_RE.search(message):
        out["phone"] = re.sub(r"[\s.-]", "", m.group(0))
    return out


class LLM:
    """Calls Claude with structured output. Model and effort come from the environment."""

    def __init__(self) -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
        self.effort = os.getenv("CLAUDE_EFFORT", "low")

    def __call__(self, question: str, history: list[dict], hits: list[Chunk]) -> dict:
        excerpts = "\n".join(f'<excerpt id="{c.id}">\n{c.text}\n</excerpt>' for c in hits)
        messages = history[-6:] + [
            {"role": "user", "content": f"<excerpts>\n{excerpts}\n</excerpts>\n\nCustomer: {question}"}
        ]
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            messages=messages,
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            return {"answer": "", "sources": [], "needs_human": True,
                    "handoff_reason": "model declined", "lead": {}}
        text = next(b.text for b in resp.content if b.type == "text")
        out = json.loads(text)
        out["_usage"] = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return out


class DemoLLM:
    """Offline stand-in used when no API key is set: extractive answer from the best excerpt.
    Lets the demo, tests and evals run with zero cost."""

    def __call__(self, question: str, history: list[dict], hits: list[Chunk]) -> dict:
        best = hits[0]
        sentences = [s.strip("- ").strip() for s in re.split(r"(?<=[.!?])\s+|\n", best.text) if s.strip()]
        q = set(tokenize(question, expand=True))
        sentences.sort(key=lambda s: len(q & set(tokenize(s))), reverse=True)
        booking = re.search(r"\b(book|reserve|đặt)\b", question, re.IGNORECASE)
        return {
            "answer": " ".join(sentences[:2]),
            "sources": [best.id],
            "needs_human": bool(booking),
            "handoff_reason": "booking request" if booking else "",
            "lead": {"name": "", "email": "", "phone": "", "interest": best.title if booking else ""},
        }


def default_llm():
    has_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")
    if has_key and os.getenv("DEMO_MODE") != "1":
        return LLM()
    return DemoLLM()


class SupportAgent:
    def __init__(self, kb: KnowledgeBase, llm=None):
        self.kb = kb
        self.llm = llm or default_llm()

    def reply(self, question: str, history: list[dict] | None = None, lead: Lead | None = None) -> Reply:
        history = history or []
        lead = lead or Lead()
        lead.merge(extract_contact(question))

        if wants_human(question):
            return Reply(HANDOFF_REPLY if not lead.has_contact else
                         "Thanks! A consultant will contact you shortly.",
                         [], True, "customer asked for a person or is upset", "handoff_trigger", asdict(lead))

        hits = [] if self.kb.unknown_names(question) else [c for c, _ in self.kb.search(question)]
        if not hits:
            if lead.has_contact:
                return Reply("Thanks, we have your details. A consultant will contact you shortly.",
                             [], True, "contact details left", "contact_only", asdict(lead))
            return Reply(HANDOFF_REPLY, [], True, "no matching document", "no_context", asdict(lead))

        try:
            out = self.llm(question, history, hits)
        except Exception as exc:  # API down, timeout, bad JSON: never leave the customer without a reply
            return Reply(HANDOFF_REPLY, [], True, f"llm error: {type(exc).__name__}", "llm_error", asdict(lead))

        usage = out.get("_usage") or {}
        lead.merge(out.get("lead") or {})
        valid_ids = {c.id for c in hits}
        sources = [s for s in out.get("sources", []) if s in valid_ids] or [hits[0].id]
        answer = out.get("answer", "").strip()

        context = "\n".join(c.text for c in hits) + "\n" + question
        if bad := unsupported_numbers(answer, context):
            return Reply(HANDOFF_REPLY, [], True, f"unsupported numbers: {sorted(bad)}",
                         "number_check", asdict(lead), usage)

        handoff = bool(out.get("needs_human"))
        if any(HANDOFF_MARK in c.text for c in hits if c.id in sources):
            handoff, out["handoff_reason"] = True, "topic marked [HANDOFF] in the docs"
        answer = answer.replace(HANDOFF_MARK, "").strip()
        if handoff and not lead.has_contact:
            answer = (answer + " " if answer else "") + (
                "A consultant can help with the rest. What's the best phone number or email to reach you?")
        return Reply(answer, sources, handoff, out.get("handoff_reason", ""), "", asdict(lead), usage)
