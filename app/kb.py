"""Knowledge base: loads Markdown docs, splits them by heading, ranks chunks with BM25.

BM25 keeps the demo free of an embeddings dependency. Swap `search` for a vector
store when a client's docs grow past a few hundred pages.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9à-ỹđ]+", re.IGNORECASE)
_STOP = set(
    "a an the and or of to in on for is are be do does can i you we my your our it this that "
    "with at by from what how when where which who will would should there their any me have has".split()
)


# Customers rarely use the words the docs use. Map common phrasings onto doc vocabulary.
_SYNONYMS = {
    "much": "price", "cost": "price", "costs": "price", "fee": "price", "giá": "price",
    "cancel": "cancellation", "cancelling": "cancellation", "hủy": "cancellation",
    "leave": "departure", "depart": "departure", "start": "departure", "time": "departure",
    "pay": "payment", "deposit": "deposit", "kids": "children", "child": "children",
    "veggie": "vegetarian", "vegan": "vegetarian", "team": "team", "company": "companies",
}


def tokenize(text: str, expand: bool = False) -> list[str]:
    toks = [t for t in (m.group(0).lower() for m in _TOKEN.finditer(text)) if t not in _STOP]
    if expand:
        toks += [_SYNONYMS[t] for t in toks if t in _SYNONYMS] * 2  # intent words weigh more
    return toks


@dataclass(frozen=True)
class Chunk:
    id: str          # e.g. "policies.md#cancellation"
    title: str       # heading text
    source: str      # file name
    text: str


def load_chunks(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        current_title, lines = path.stem, []

        def flush() -> None:
            body = "\n".join(lines).strip()
            if body:
                slug = re.sub(r"[^a-z0-9]+", "-", current_title.lower()).strip("-")
                chunks.append(Chunk(f"{path.name}#{slug}", current_title, path.name, body))

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                flush()
                current_title, lines = line[3:].strip(), []
            elif line.startswith("# "):
                continue
            else:
                lines.append(line)
        flush()
    return chunks


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.4):
        if not chunks:
            raise ValueError("Knowledge base is empty: add .md files to the docs folder")
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._docs = [Counter(tokenize(c.title + " " + c.text)) for c in chunks]
        self._lens = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._lens) / len(self._lens)
        df = Counter(t for d in self._docs for t in d)
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_dir(cls, docs_dir: str | Path) -> "KnowledgeBase":
        return cls(load_chunks(Path(docs_dir)))

    def unknown_names(self, query: str) -> list[str]:
        """Capitalised words (places, brands) that appear nowhere in the docs, e.g. 'Japan'.
        A question about something the docs never mention should go to a person, not to
        the closest-looking chunk."""
        words = re.findall(r"\b(?:to|in|from|visit|about|go)\s+([A-Z][\w]+)", query)
        return [w for w in words if w.lower() not in self._idf]

    def search(self, query: str, top_k: int = 3, min_score: float = 0.5) -> list[tuple[Chunk, float]]:
        q = tokenize(query, expand=True)
        scored = []
        for chunk, doc, length in zip(self.chunks, self._docs, self._lens):
            s = 0.0
            for t in q:
                f = min(doc.get(t, 0), 1)  # presence, not count: short FAQ answers repeat names
                if f:
                    s += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self._avg))
            if s >= min_score:
                scored.append((chunk, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
