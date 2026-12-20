"""A small, dependency-free retrieval index (TF-IDF + cosine similarity).

The point is a retrieval layer you can actually run and check: it chunks
documents into passages, scores them against a query, and always returns the
source file and line so every answer can be traced back.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

DIACRITICS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
ARABIC_PUNCT = "،؛؟۔٪\u060c\u061b\u061f\u066a\u066b\u066c\u06d4"
LETTER_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})

STOPWORDS = {
    "من", "الى", "في", "على", "عن", "مع", "هذا", "هذه", "ذلك", "التي", "الذي",
    "كان", "كانت", "هو", "هي", "هم", "انا", "انت", "نحن", "كل", "ما", "لا",
    "the", "a", "an", "of", "to", "in", "on", "and", "or", "is", "are", "was",
    "it", "for", "with", "as", "at", "by", "that", "this",
}


def tokenize(text: str) -> list[str]:
    """Normalize Arabic spelling, then split into lowercase word tokens."""
    text = DIACRITICS.sub("", text).translate(LETTER_MAP).replace("\u0640", "")
    for mark in ARABIC_PUNCT:
        text = text.replace(mark, " ")
    words = re.findall(r"\w+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


@dataclass
class Document:
    doc_id: str
    text: str
    source: str = ""
    start_line: int = 1


@dataclass
class Hit:
    doc_id: str
    score: float
    text: str
    source: str
    start_line: int


@dataclass
class TfidfIndex:
    """Inverted index with TF-IDF weights and cosine similarity scoring."""

    passages: list[Document] = field(default_factory=list)
    df: dict[str, int] = field(default_factory=dict)
    vectors: list[dict[str, float]] = field(default_factory=list)
    _built: bool = False

    # ---------- building ----------
    def add_document(self, doc_id: str, text: str, source: str = "", start_line: int = 1) -> None:
        self.passages.append(Document(doc_id, text, source, start_line))
        self._built = False

    def add_file(self, path: str | Path, chunk_sentences: int = 4) -> int:
        """Split a text file into passage chunks and index them.

        Returns the number of passages added.
        """
        path = Path(path)
        raw = path.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()
        chunk: list[str] = []
        chunk_start = 1
        added = 0
        for number, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            if not chunk:
                chunk_start = number
            chunk.append(stripped)
            ends = stripped[-1] in "؟?!.;:۔"
            if ends or len(chunk) >= chunk_sentences:
                self.add_document(
                    f"{path.name}#{added}",
                    " ".join(chunk),
                    source=str(path),
                    start_line=chunk_start,
                )
                added += 1
                chunk = []
        if chunk:
            self.add_document(f"{path.name}#{added}", " ".join(chunk), source=str(path), start_line=chunk_start)
            added += 1
        return added

    def build(self) -> "TfidfIndex":
        self.df = {}
        tokenized = [tokenize(p.text) for p in self.passages]
        for tokens in tokenized:
            for term in set(tokens):
                self.df[term] = self.df.get(term, 0) + 1
        total = len(self.passages)
        self.vectors = []
        for tokens in tokenized:
            counts: dict[str, int] = {}
            for term in tokens:
                counts[term] = counts.get(term, 0) + 1
            vector = {
                term: (1 + math.log(count)) * math.log((1 + total) / (1 + self.df.get(term, 0)) + 1)
                for term, count in counts.items()
            }
            norm = math.sqrt(sum(w * w for w in vector.values())) or 1.0
            self.vectors.append({term: w / norm for term, w in vector.items()})
        self._built = True
        return self

    # ---------- searching ----------
    def search(self, query: str, k: int = 3) -> list[Hit]:
        if not self._built:
            self.build()
        tokens = tokenize(query)
        if not tokens:
            return []
        total = len(self.passages)
        counts: dict[str, int] = {}
        for term in tokens:
            counts[term] = counts.get(term, 0) + 1
        query_vector = {
            term: (1 + math.log(count)) * math.log((1 + total) / (1 + self.df.get(term, 0)) + 1)
            for term, count in counts.items()
            if term in self.df
        }
        norm = math.sqrt(sum(w * w for w in query_vector.values()))
        if not norm:
            return []
        query_vector = {term: w / norm for term, w in query_vector.items()}
        scored: list[Hit] = []
        for passage, vector in zip(self.passages, self.vectors):
            score = sum(weight * vector.get(term, 0.0) for term, weight in query_vector.items())
            if score > 0:
                scored.append(Hit(passage.doc_id, round(score, 6), passage.text, passage.source, passage.start_line))
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:k]

    # ---------- persistence ----------
    def save(self, path: str | Path) -> None:
        payload = {
            "version": 1,
            "passages": [p.__dict__ for p in self.passages],
            "df": self.df,
            "vectors": self.vectors,
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TfidfIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        index = cls()
        index.passages = [Document(**item) for item in payload["passages"]]
        index.df = payload["df"]
        index.vectors = payload["vectors"]
        index._built = True
        return index
