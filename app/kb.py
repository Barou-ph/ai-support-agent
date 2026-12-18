"""Knowledge base: loads the client's docs (Markdown, PDF, TXT), splits them into chunks
and ranks them for a question.

Retrieval is hybrid when an embeddings key is set:
- BM25 catches exact words (tour names, "deposit", "visa").
- Vector search catches meaning ("can I bring my kids" -> "children policy"), any language.
- The two rankings are merged with Reciprocal Rank Fusion, so neither has to be tuned
  against the other's score scale.
Without a key it runs BM25 only, which keeps the demo free.
"""
from __future__ import annotations

import hashlib
import math
import os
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


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _split(text: str, size: int = 1200) -> list[str]:
    """Paragraph-aligned pieces of at most ~size characters."""
    parts, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if cur and len(cur) + len(para) > size:
            parts.append(cur)
            cur = ""
        cur = (cur + "\n\n" + para).strip()
    if cur:
        parts.append(cur)
    return parts


def load_pdf(path: Path) -> list[Chunk]:
    """One chunk per page (split further if a page is long). Title = file + page number,
    so the source shown to the customer says where to look."""
    from pypdf import PdfReader

    chunks = []
    for n, page in enumerate(PdfReader(path).pages, start=1):
        text = re.sub(r"[ \t]+", " ", page.extract_text() or "").strip()
        for i, piece in enumerate(_split(text)):
            suffix = f"-{i + 1}" if i else ""
            chunks.append(Chunk(f"{path.name}#p{n}{suffix}", f"{path.stem} (page {n})", path.name, piece))
    return chunks


def load_txt(path: Path) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    return [Chunk(f"{path.name}#{i + 1}", path.stem, path.name, piece) for i, piece in enumerate(_split(text))]


def load_chunks(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.pdf")):
        chunks += load_pdf(path)
    for path in sorted(docs_dir.glob("*.txt")):
        chunks += load_txt(path)
    for path in sorted(docs_dir.glob("*.md")):
        current_title, lines = path.stem, []

        def flush() -> None:
            body = "\n".join(lines).strip()
            if body:
                chunks.append(Chunk(f"{path.name}#{_slug(current_title)}", current_title, path.name, body))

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


class VoyageEmbedder:
    """Voyage AI embeddings (Anthropic's recommended embeddings provider)."""

    url = "https://api.voyageai.com/v1/embeddings"

    def __init__(self, api_key: str, model: str | None = None):
        self.api_key = api_key
        self.model = model or os.getenv("VOYAGE_MODEL", "voyage-4")

    def __call__(self, texts: list[str], input_type: str) -> list[list[float]]:
        import httpx

        out: list[list[float]] = []
        for i in range(0, len(texts), 128):
            r = httpx.post(self.url, timeout=30,
                           headers={"Authorization": f"Bearer {self.api_key}"},
                           json={"input": texts[i:i + 128], "model": self.model, "input_type": input_type})
            r.raise_for_status()
            out += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        return out


def default_embedder():
    key = os.getenv("VOYAGE_API_KEY")
    return VoyageEmbedder(key) if key else None


class VectorIndex:
    """Normalised embedding matrix with cosine search. Cached on disk by content hash, so a
    restart doesn't pay to embed unchanged docs again. Fine up to tens of thousands of chunks;
    past that, store the same vectors in pgvector or Qdrant."""

    def __init__(self, chunks: list[Chunk], embed, cache_dir: Path | None = None):
        import numpy as np

        self.np, self.embed = np, embed
        texts = [f"{c.title}\n{c.text}" for c in chunks]
        key = hashlib.sha256((getattr(embed, "model", "") + "\0".join(texts)).encode()).hexdigest()[:16]
        cache = cache_dir / f"vectors-{key}.npy" if cache_dir else None
        if cache and cache.exists():
            m = np.load(cache)
        else:
            m = np.asarray(embed(texts, "document"), dtype=np.float32)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, m)
        self.matrix = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)

    def search(self, query: str, top_k: int, min_sim: float) -> list[tuple[int, float]]:
        q = self.np.asarray(self.embed([query], "query")[0], dtype=self.np.float32)
        sims = self.matrix @ (q / max(float(self.np.linalg.norm(q)), 1e-9))
        order = self.np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in order if sims[i] >= min_sim]


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.4,
                 embedder=None, cache_dir: Path | None = None, min_sim: float = 0.5):
        if not chunks:
            raise ValueError("Knowledge base is empty: add .md, .pdf or .txt files to the docs folder")
        self.chunks = chunks
        self.vectors = VectorIndex(chunks, embedder, cache_dir) if embedder else None
        self.min_sim = min_sim
        self.k1, self.b = k1, b
        self._docs = [Counter(tokenize(c.title + " " + c.text)) for c in chunks]
        self._lens = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._lens) / len(self._lens)
        df = Counter(t for d in self._docs for t in d)
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_dir(cls, docs_dir: str | Path, embedder="auto") -> "KnowledgeBase":
        docs_dir = Path(docs_dir)
        embedder = default_embedder() if embedder == "auto" else embedder
        return cls(load_chunks(docs_dir), embedder=embedder, cache_dir=docs_dir / ".cache")

    @property
    def mode(self) -> str:
        return "hybrid" if self.vectors else "bm25"

    def unknown_names(self, query: str) -> list[str]:
        """Capitalised words (places, brands) that appear nowhere in the docs, e.g. 'Japan'.
        A question about something the docs never mention should go to a person, not to
        the closest-looking chunk."""
        words = re.findall(r"\b(?:to|in|from|visit|about|go)\s+([A-Z][\w]+)", query)
        return [w for w in words if w.lower() not in self._idf]

    def search(self, query: str, top_k: int = 3, min_score: float = 0.5) -> list[tuple[Chunk, float]]:
        bm25 = self.bm25(query, top_k * 3, min_score)
        if not self.vectors:
            return bm25[:top_k]
        # Reciprocal Rank Fusion: score = sum of 1 / (60 + rank) over the rankings a chunk is in.
        vec = [(self.chunks[i], s) for i, s in self.vectors.search(query, top_k * 3, self.min_sim)]
        fused: dict[str, float] = {}
        by_id = {}
        for ranking in (bm25, vec):
            for rank, (chunk, _) in enumerate(ranking):
                fused[chunk.id] = fused.get(chunk.id, 0.0) + 1 / (60 + rank + 1)
                by_id[chunk.id] = chunk
        best = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(by_id[i], s) for i, s in best]

    def bm25(self, query: str, top_k: int = 3, min_score: float = 0.5) -> list[tuple[Chunk, float]]:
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
