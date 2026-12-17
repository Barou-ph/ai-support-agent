"""Runs the agent on evals/cases.json and scores: right source, right hand-off decision, key fact present.

    python -m scripts.eval            # uses Claude if ANTHROPIC_API_KEY is set, else demo mode
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent import SupportAgent  # noqa: E402
from app.kb import KnowledgeBase  # noqa: E402


def main() -> int:
    cases = json.loads((ROOT / "evals" / "cases.json").read_text())
    agent = SupportAgent(KnowledgeBase.from_dir(ROOT / "docs"))
    print(f"mode: {type(agent.llm).__name__}\n")
    passed = 0
    for c in cases:
        r = agent.reply(c["q"])
        checks = [r.handoff == c["handoff"]]
        if "source" in c:
            checks.append(c["source"] in r.sources)
        if "must_contain" in c:
            checks.append(c["must_contain"] in r.answer)
        ok = all(checks)
        passed += ok
        flag = "PASS" if ok else "FAIL"
        print(f"[{flag}] {c['q']}\n       handoff={r.handoff} guard={r.guardrail or '-'} sources={r.sources}\n       {r.answer[:160]}")
    print(f"\n{passed}/{len(cases)} passed")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
