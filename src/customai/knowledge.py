"""The assistant's documents: split into passages and searched with BM25."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".csv", ".json", ".jsonl", ".yaml", ".yml", ".html", ".htm"}
CHUNK_CHARS = 1200
WORD = re.compile(r"[^\W_]+", re.UNICODE)
TAG = re.compile(r"<[^>]+>")
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their then there "
    "these they this to was will with".split()
)


def terms(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOPWORDS]


@dataclass
class Chunk:
    source: str
    text: str
    counts: Counter = field(repr=False, default_factory=Counter)
    length: int = 0


def split(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Split on blank lines, then pack paragraphs into passages of up to `size` characters.
    A paragraph longer than that is cut on sentence ends, then hard."""
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        while len(paragraph) > size:
            cut = max(paragraph.rfind(". ", 0, size), paragraph.rfind("\n", 0, size))
            cut = cut + 1 if cut > size // 2 else size
            pieces.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if paragraph:
            pieces.append(paragraph)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > size:
            chunks.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


class KnowledgeBase:
    """Passages from the assistant's documents, ranked with BM25 (k1 = 1.2, b = 0.75)."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.document_frequency: Counter = Counter()
        self.skipped: list[str] = []

    def add_text(self, source: str, text: str) -> int:
        added = 0
        for passage in split(text):
            words = terms(passage)
            if not words:
                continue
            chunk = Chunk(source, passage, Counter(words), len(words))
            self.chunks.append(chunk)
            self.document_frequency.update(chunk.counts.keys())
            added += 1
        return added

    def add_path(self, path: Path, root: Path) -> None:
        """Add a file, or every text file under a folder, in a stable order. Hidden files are skipped."""
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for file in files:
            relative = file.relative_to(root) if file.is_relative_to(root) else file
            if any(part.startswith(".") for part in relative.parts):
                continue
            if file.suffix.lower() not in TEXT_SUFFIXES:
                self.skipped.append(relative.as_posix())
                continue
            try:
                text = file.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                self.skipped.append(relative.as_posix())
                continue
            if file.suffix.lower() in (".html", ".htm"):
                text = TAG.sub(" ", text)
            self.add_text(relative.as_posix(), text)

    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        """The k passages that best match the query, best first. Passages sharing no word with it are left out."""
        if k <= 0 or not self.chunks:
            return []
        n = len(self.chunks)
        average = sum(c.length for c in self.chunks) / n
        scored: list[tuple[float, int, Chunk]] = []
        query_terms = set(terms(query))
        for index, chunk in enumerate(self.chunks):
            score = 0.0
            for term in query_terms:
                tf = chunk.counts.get(term, 0)
                if not tf:
                    continue
                df = self.document_frequency[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * chunk.length / average))
            if score > 0:
                scored.append((score, index, chunk))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [chunk for _, _, chunk in scored[:k]]
