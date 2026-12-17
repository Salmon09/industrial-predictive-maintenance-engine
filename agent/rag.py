"""Retrieval over the maintenance knowledge base (markdown manuals).

Chunks each manual by its '## ' sections and retrieves with TF-IDF cosine
similarity. It runs offline at zero cost; swap in an embedding model + vector DB
(ChromaDB / Pinecone) by replacing `Retriever.search` if needed.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pdm import config as C  # noqa: E402


@dataclass
class Chunk:
    source: str
    section: str
    text: str


def load_chunks(folder: Path = C.KNOWLEDGE_DIR) -> list[Chunk]:
    chunks = []
    for f in sorted(folder.glob("*.md")):
        doc = f.read_text(encoding="utf-8")
        title = doc.splitlines()[0].lstrip("# ").strip()
        for part in re.split(r"\n(?=## )", doc):
            head = part.splitlines()[0].lstrip("# ").strip()
            section = title if head == title else f"{title} > {head}"
            chunks.append(Chunk(f.name, section, part.strip()))
    return chunks


class Retriever:
    def __init__(self):
        self.chunks = load_chunks()
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(
            [f"{c.section}\n{c.text}" for c in self.chunks])

    def section(self, source: str, heading: str) -> dict | None:
        """Fetch a specific section of a manual (e.g. its 'Recommended actions')."""
        for c in self.chunks:
            if c.source == source and c.section.endswith(heading):
                return {"source": c.source, "section": c.section, "score": 1.0, "text": c.text}
        return None

    def search(self, query: str, k: int = 3) -> list[dict]:
        sims = cosine_similarity(self.vec.transform([query]), self.matrix)[0]
        top = sims.argsort()[::-1][:k]
        return [{"source": self.chunks[i].source, "section": self.chunks[i].section,
                 "score": round(float(sims[i]), 3), "text": self.chunks[i].text}
                for i in top if sims[i] > 0]
