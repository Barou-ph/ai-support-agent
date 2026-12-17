from pathlib import Path

import pytest

from app.agent import Lead, SupportAgent, unsupported_numbers, wants_human
from app.kb import KnowledgeBase

DOCS = Path(__file__).resolve().parent.parent / "docs"


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase.from_dir(DOCS)


class FakeLLM:
    """Returns a fixed model output so guardrails can be tested without the API."""
    def __init__(self, out):
        self.out, self.calls = out, 0

    def __call__(self, q, h, hits):
        self.calls += 1
        out = dict(self.out)
        out.setdefault("sources", [hits[0].id])
        return out


def out(answer, needs_human=False, lead=None):
    return {"answer": answer, "needs_human": needs_human, "handoff_reason": "",
            "lead": lead or {"name": "", "email": "", "phone": "", "interest": ""}}


def test_retrieval_finds_right_section(kb):
    assert kb.search("cancellation refund rules")[0][0].id == "policies.md#cancellation"
    assert kb.search("how much is the Da Lat tour")[0][0].source == "tours.md"
    assert kb.search("vegetarian food")[0][0].id.startswith("faq.md#do-you-offer-vegetarian")


def test_unrelated_question_hands_off_without_calling_model(kb):
    llm = FakeLLM(out("x"))
    r = SupportAgent(kb, llm).reply("Do you sell iPhones?")
    assert r.handoff and r.guardrail == "no_context" and llm.calls == 0


def test_invented_price_is_blocked(kb):
    llm = FakeLLM(out("The Da Lat tour costs 2,990,000 VND per adult."))
    r = SupportAgent(kb, llm).reply("How much is the Da Lat tour?")
    assert r.handoff and r.guardrail == "number_check"
    assert "2,990,000" not in r.answer


def test_grounded_price_passes(kb):
    llm = FakeLLM(out("The Da Lat 3D2N tour is 3,490,000 VND per adult."))
    r = SupportAgent(kb, llm).reply("How much is the Da Lat tour?")
    assert not r.handoff and "3,490,000" in r.answer and r.sources


def test_angry_customer_goes_to_human(kb):
    llm = FakeLLM(out("x"))
    r = SupportAgent(kb, llm).reply("This is unacceptable, I want a refund now")
    assert r.handoff and r.guardrail == "handoff_trigger" and llm.calls == 0


def test_model_error_still_replies(kb):
    def broken(*a):
        raise TimeoutError
    r = SupportAgent(kb, broken).reply("What time does the Da Lat tour leave?")
    assert r.handoff and r.answer and r.guardrail == "llm_error"


def test_lead_contact_captured_from_message(kb):
    lead = Lead()
    SupportAgent(kb, FakeLLM(out("Sure."))).reply(
        "I want to book Da Lat for 2 people, my email is anh.tran@gmail.com, phone 0903 123 456", lead=lead)
    assert lead.email == "anh.tran@gmail.com" and lead.phone == "0903123456"


def test_model_needs_human_asks_for_contact(kb):
    r = SupportAgent(kb, FakeLLM(out("Group prices are quoted on request.", needs_human=True))).reply(
        "Price for team building for 60 people?")
    assert r.handoff and "phone number or email" in r.answer


def test_fake_source_ids_are_dropped(kb):
    llm = FakeLLM({**out("Bring a light jacket."), "sources": ["made-up.md#x"]})
    r = SupportAgent(kb, llm).reply("What should I bring to Da Lat?")
    assert r.sources and all(s != "made-up.md#x" for s in r.sources)


def test_helpers():
    assert unsupported_numbers("costs 3,490,000 VND", "Price: 3,490,000 VND") == set()
    assert unsupported_numbers("costs 3.5 million", "Price: 3,490,000") == {"35"}
    assert wants_human("can I talk to a real person")
    assert not wants_human("what time do we leave")


def test_topic_marked_handoff_in_docs(kb):
    r = SupportAgent(kb, FakeLLM(out("We build a custom program for groups."))).reply(
        "Team building price for 80 people?")
    assert r.handoff and "HANDOFF" not in r.answer


def test_place_not_in_docs_goes_to_human(kb):
    llm = FakeLLM(out("Yes!"))
    r = SupportAgent(kb, llm).reply("Do you have tours to Japan?")
    assert r.handoff and llm.calls == 0
