"""Hybrid search: BM25 (SQLite FTS5) + dense vectors (E5), fused with Reciprocal Rank Fusion.

Why hybrid?
- BM25 matches exact tokens: 'RT245', '88:88', 'PPP', 'SFP', 'Freebox Pop'.
- Dense vectors match meaning: 'internet rame' ~ 'débit faible'. (A dense vector, or
  "embedding", is a list of 384 numbers computed by a small neural network; texts with
  close meanings get close vectors, so the nearest vectors are the most related texts.)
- RRF combines the two *rankings* (not the raw scores, which have different scales):
      score(doc) = sum over rankings of 1 / (RRF_K + rank)
"""

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from freeassist.kb.embed import Embedder

Source = Literal["kb", "rt"]
Mode = Literal["bm25", "dense", "hybrid"]

RRF_K = 60  # standard value from the RRF paper (Cormack et al., 2009)
CANDIDATES = 50  # how many docs each method proposes before fusion
# Small bonus when a doc's tags mention the subscriber's equipment (e.g. 'Freebox Pop').
# It is about the gap between rank 1 and rank 5, so it only reorders close results.
TAG_BOOST = 0.005
# BM25 column weights: rt_number, title, body, tags. A title match is a strong signal.
BM25_WEIGHTS = (10.0, 3.0, 1.0, 1.0)
PREFIX_LEN = 6  # words longer than this are searched by their first 6 letters
RERANK_CANDIDATES = 30  # fused results the optional reranker reads again (see kb/rerank.py)
RERANK_CHARS = 600  # how much of each candidate it reads: title + start of the body
_RT_NUMBER_RE = re.compile(r"\bRT\s?(\d+)\b", re.IGNORECASE)

STOPWORDS = {
    "le",
    "la",
    "les",
    "un",
    "une",
    "des",
    "de",
    "du",
    "d",
    "l",
    "et",
    "ou",
    "a",
    "à",
    "au",
    "aux",
    "en",
    "pour",
    "par",
    "sur",
    "dans",
    "avec",
    "ne",
    "pas",
    "plus",
    "est",
    "il",
    "elle",
    "je",
    "j",
    "mon",
    "ma",
    "mes",
    "son",
    "sa",
    "ses",
    "se",
    "s",
    "que",
    "qui",
    "quoi",
    "comment",
    "ce",
    "cette",
    "y",
    "me",
    "m",
    "on",
    "the",
    "abonné",
    "client",
}


class Scorer(Protocol):
    def scores(self, query: str, texts: list[str]) -> list[float]: ...


@dataclass
class Hit:
    doc_id: int
    source: str
    ref: str
    rt_number: str | None
    title: str
    body: str
    tags: str
    url: str | None
    score: float

    @property
    def label(self) -> str:
        """Short citation: 'RT242', 'art.307', or the title for un-numbered RTs."""
        if self.source == "kb":
            return f"art.{self.ref}"
        return self.rt_number or self.title[:40]


def fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query: quoted words joined with OR.

    - Quoting avoids FTS5 syntax errors on characters like ':', '+', '#', '-'.
    - OR keeps recall high; BM25 then ranks docs matching more (and rarer) words first.
    - Long words are cut to a prefix query ("prélevée" -> "prélev"*), a cheap French
      "stemmer": FTS5 has none, and it lets "prélevée" match "prélèvement".
      Measured on the gold set: BM25 Recall@5 0.61 -> 0.67.
    """
    words = dict.fromkeys(w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS)
    terms = (f'"{w[:PREFIX_LEN]}"*' if len(w) > PREFIX_LEN else f'"{w}"' for w in words)
    return " OR ".join(terms)


class Searcher:
    def __init__(
        self, index_dir: Path, embedder: Embedder | None = None, reranker: Scorer | None = None
    ) -> None:
        self.reranker = reranker
        db_path = (index_dir / "index.sqlite3").as_posix()
        self.db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        self.embedder = embedder
        data = np.load(index_dir / "embeddings.npz")
        self.ids: np.ndarray = data["ids"]
        self.vectors: np.ndarray = data["vectors"]
        source_by_id = dict(self.db.execute("SELECT id, source FROM docs"))
        self.sources = np.array([source_by_id[int(i)] for i in self.ids])

        row = self.db.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()
        if embedder and row and row[0] != embedder.model_name:
            raise ValueError(
                f"index was built with {row[0]} but the query model is {embedder.model_name}; "
                "run `uv run freeassist index` again"
            )

    def bm25_ids(self, query: str, source: Source, k: int = CANDIDATES) -> list[int]:
        match = fts_query(query)
        if not match:
            return []
        weights = ", ".join(str(w) for w in BM25_WEIGHTS)
        rows = self.db.execute(
            f"SELECT d.id FROM docs_fts JOIN docs d ON d.id = docs_fts.rowid"
            f" WHERE docs_fts MATCH ? AND d.source = ?"
            f" ORDER BY bm25(docs_fts, {weights}) LIMIT ?",
            (match, source, k),
        )
        return [doc_id for (doc_id,) in rows]

    def dense_ids(self, query: str, source: Source, k: int = CANDIDATES) -> list[int]:
        if self.embedder is None:
            raise ValueError("dense search needs an Embedder")
        mask = self.sources == source
        scores = self.vectors[mask] @ self.embedder.embed_query(query)  # cosine (unit vectors)
        best = np.argsort(-scores)[:k]
        return [int(i) for i in self.ids[mask][best]]

    def search(
        self,
        query: str,
        source: Source,
        k: int = 5,
        mode: Mode = "hybrid",
        boost_tags: tuple[str, ...] = (),
        alt_queries: tuple[str, ...] = (),
        rerank: bool = True,
    ) -> list[Hit]:
        """Hybrid search. `alt_queries` (e.g. the advisor's raw words next to the LLM's
        rewrite) are ranked too and fused in the same RRF, so one bad wording cannot hide
        a document that the other wording finds."""
        # 1) One ranking per method (BM25, dense) and per wording of the question.
        rankings = []
        for q in (query, *alt_queries):
            if mode in ("bm25", "hybrid"):
                rankings.append(self.bm25_ids(q, source))
            if mode in ("dense", "hybrid"):
                rankings.append(self.dense_ids(q, source))

        # 2) Reciprocal Rank Fusion: a doc ranked high by several rankings wins.
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, doc_id in enumerate(ranking, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)

        # 3) Small bonus for docs about the subscriber's own Freebox model.
        hits = [self._hit(doc_id, score) for doc_id, score in scores.items()]
        wanted = [t.lower() for t in boost_tags]
        for hit in hits:
            if any(t in hit.tags.lower() for t in wanted):
                hit.score += TAG_BOOST
        hits.sort(key=lambda h: h.score, reverse=True)
        # 4) Optional: a cross-encoder reads the top 30 again and reorders them.
        if rerank and self.reranker and source == "kb":
            top = hits[:RERANK_CANDIDATES]
            texts = [f"{h.title}\n{h.body[:RERANK_CHARS]}" for h in top]
            order = sorted(zip(self.reranker.scores(query, texts), top), key=lambda p: -p[0])
            hits = [h for _, h in order] + hits[RERANK_CANDIDATES:]

        # 5) An RT number is an identifier: look it up exactly and pin it first.
        # Otherwise dense noise could outvote BM25's exact match in the fusion.
        if source == "rt":
            pinned = self._rt_number_hits(query)
            pinned_ids = {h.doc_id for h in pinned}
            hits = pinned + [h for h in hits if h.doc_id not in pinned_ids]
        return hits[:k]

    def get_by_ref(self, ref: str) -> Hit | None:
        """Fetch one doc by its source reference (article number or RT id)."""
        row = self.db.execute("SELECT id FROM docs WHERE ref = ?", (ref,)).fetchone()
        return self._hit(row[0], score=1.0) if row else None

    def _rt_number_hits(self, query: str) -> list[Hit]:
        hits = []
        for number in _RT_NUMBER_RE.findall(query):
            row = self.db.execute(
                "SELECT id FROM docs WHERE rt_number = ?", (f"RT{number}",)
            ).fetchone()
            if row:
                hits.append(self._hit(row[0], score=1.0))
        return hits

    def _hit(self, doc_id: int, score: float) -> Hit:
        row = self.db.execute(
            "SELECT id, source, ref, rt_number, title, body, tags, url FROM docs WHERE id = ?",
            (doc_id,),
        ).fetchone()
        return Hit(*row, score=score)
