from pathlib import Path

from app.kb import Chunk, KnowledgeBase, load_chunks


def _tiny_pdf(path: Path, pages: list[str]) -> None:
    """Writes a minimal valid PDF with one line of text per page (no PDF library needed)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode()}\nendstream")
        content_id = len(objs)
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    path.write_bytes(out)


def test_pdf_and_txt_are_loaded_with_page_sources(tmp_path):
    _tiny_pdf(tmp_path / "brochure.pdf", ["Airport pickup costs 15 USD per car.", "Visa letters take 3 days."])
    (tmp_path / "notes.txt").write_text("Office opens at 8 AM.\n\nWe close on public holidays.")
    chunks = load_chunks(tmp_path)
    ids = [c.id for c in chunks]
    assert "brochure.pdf#p1" in ids and "brochure.pdf#p2" in ids and "notes.txt#1" in ids
    kb = KnowledgeBase(chunks)
    assert kb.search("how much is the airport pickup")[0][0].id == "brochure.pdf#p1"


class FakeEmbedder:
    """Maps texts onto 3 'meaning' axes by keyword, standing in for a real embedding model."""
    model = "fake"
    axes = [("child", "kid", "baby", "family"), ("refund", "cancel", "money back"), ("food", "meal", "eat")]

    def __call__(self, texts, input_type):
        return [[float(any(w in t.lower() for w in axis)) for axis in self.axes] + [0.01] for t in texts]


def test_hybrid_finds_by_meaning_when_words_differ(tmp_path):
    chunks = [Chunk("p.md#children", "Children", "p.md", "Under 5 travel free. A family room fits 4."),
              Chunk("p.md#meals", "Meals", "p.md", "Lunch is included on every day tour.")]
    bm25_only = KnowledgeBase(chunks)
    hybrid = KnowledgeBase(chunks, embedder=FakeEmbedder(), cache_dir=tmp_path)
    q = "can I bring my baby"
    assert bm25_only.search(q) == []                       # no shared words
    assert hybrid.search(q)[0][0].id == "p.md#children"    # vector side finds it
    assert hybrid.mode == "hybrid" and bm25_only.mode == "bm25"
    assert list(tmp_path.glob("vectors-*.npy"))            # cached for the next start


def test_vector_cache_is_reused(tmp_path):
    chunks = [Chunk("a#1", "A", "a", "meal plan")]
    calls = []

    class Counting(FakeEmbedder):
        def __call__(self, texts, input_type):
            calls.append(input_type)
            return super().__call__(texts, input_type)

    KnowledgeBase(chunks, embedder=Counting(), cache_dir=tmp_path)
    KnowledgeBase(chunks, embedder=Counting(), cache_dir=tmp_path)
    assert calls.count("document") == 1
