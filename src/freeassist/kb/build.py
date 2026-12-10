"""Build the local search index from the provided knowledge base.

Input : prod_knowledge.sqlite3 (opened READ-ONLY, never modified)
Output: index/index.sqlite3  -> docs table + FTS5 (BM25) table + roaming tariff table
        index/embeddings.npz -> one dense vector per doc (for semantic search)
"""

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from freeassist.kb.clean import clean_text, parse_rt_title, split_tags
from freeassist.kb.embed import Embedder

ROAMING_URL = "https://mobile.free.fr/communications-a-l-etranger"
EMBED_MAX_CHARS = 1500  # keeps the CPU index build around one minute
RT_EMBED_CHARS = 300  # see Doc.embedding_text

# Tags that mark an article as being about Free Mobile rather than the Freebox.
MOBILE_TAGS = {
    "Mobile Free",
    "Tous forfaits mobiles",
    "Forfait Free",
    "Forfait 2€",
    "Forfait Free 5G+",
    "Série Free",
    "Espace Abonné Mobile",
    "Services Mobile Free",
    "Gestion compte Mobile",
    "Free Flex",
    "Données mobiles (DATA)",
}

# Roaming pages: one block per plan, in a fixed format (checked during the audit).
_PLAN_KEYS = {"Forfait 2 Euros": "forfait_2e", "Serie Free": "serie_free", "5G": "free_5g"}
_PLAN_LINE_RE = re.compile(r"Voici les tarifs concernant le (.+?) dans le pays .+?\s*:")

SCHEMA = """
CREATE TABLE docs (
    id        INTEGER PRIMARY KEY,
    source    TEXT NOT NULL CHECK (source IN ('kb', 'rt')),  -- article or standard response
    ref       TEXT NOT NULL,      -- article number, or RT ObjectId from the source DB
    rt_number TEXT,               -- e.g. 'RT242' (standard responses only, may be NULL)
    title     TEXT NOT NULL,
    body      TEXT NOT NULL,
    tags      TEXT NOT NULL,      -- comma-separated, as in the source
    domain    TEXT NOT NULL,      -- 'fixe', 'mobile' or 'all'
    url       TEXT
);
CREATE VIRTUAL TABLE docs_fts USING fts5(
    rt_number, title, body, tags,                 -- rt_number so that 'RT245' is searchable
    content='docs', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'   -- 'debit' matches 'débit'
);
CREATE TABLE roaming (
    country TEXT NOT NULL,
    plan    TEXT NOT NULL,        -- 'forfait_2e', 'serie_free' or 'free_5g'
    tariffs TEXT NOT NULL,
    PRIMARY KEY (country, plan)
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@dataclass
class Doc:
    source: str
    ref: str
    rt_number: str | None
    title: str
    body: str
    tags: list[str]
    domain: str
    url: str | None

    def embedding_text(self) -> str:
        # Dense vectors capture the topic, so the title and the beginning are enough.
        # BM25 still searches the full body.
        # - Articles: 90% are shorter than EMBED_MAX_CHARS anyway.
        # - Standard responses: the title states the problem ("Débit faible en fibre"), while
        #   the body is the reply to the subscriber. Embedding mostly the title raised
        #   dense Recall@5 on paraphrase queries of the gold set from 0.70 to 0.78.
        limit = RT_EMBED_CHARS if self.source == "rt" else EMBED_MAX_CHARS
        return f"{self.title}\n{self.body[:limit]}".strip()


@dataclass
class BuildStats:
    articles: int
    standard_responses: int
    rt_dropped_empty: int
    rt_dropped_duplicate: int
    roaming_rows: int
    embedded: bool


def article_domain(tags: list[str]) -> str:
    is_mobile = any(t in MOBILE_TAGS for t in tags)
    is_fixe = any(t not in MOBILE_TAGS for t in tags)
    if is_mobile and not is_fixe:
        return "mobile"
    if is_fixe and not is_mobile:
        return "fixe"
    return "all"


def rt_domain(tags: list[str]) -> str:
    has_fixe, has_mobile = "Fixe" in tags, "Mobile" in tags
    if has_fixe != has_mobile:
        return "fixe" if has_fixe else "mobile"
    return "all"


def parse_roaming(title: str, body: str) -> list[tuple[str, str, str]]:
    """One roaming page -> [(country, plan, tariffs), ...] (3 plans per country)."""
    country = clean_text(title.split(":", 1)[1])
    rows = []
    for block in re.split(r"#{5,}", body):
        m = _PLAN_LINE_RE.search(block)
        if not m:
            continue
        plan = next(key for label, key in _PLAN_KEYS.items() if label in m.group(1))
        rows.append((country, plan, clean_text(block[m.end() :])))
    return rows


def read_source(kb_path: Path) -> tuple[list[Doc], list[tuple[str, str, str]], BuildStats]:
    src = sqlite3.connect(f"file:{kb_path.as_posix()}?mode=ro", uri=True)
    docs: list[Doc] = []
    roaming: list[tuple[str, str, str]] = []

    # 1) Help articles. Roaming pages are structured price data: they go to their own table.
    for url, title, tags, body in src.execute(
        "SELECT url, title, tags, content_without_url FROM assistance ORDER BY rowid"
    ):
        if url == ROAMING_URL:
            roaming.extend(parse_roaming(title, body))
            continue
        tag_list = split_tags(tags)
        docs.append(
            Doc(
                source="kb",
                ref=url.rsplit("/", 1)[-1],
                rt_number=None,
                title=clean_text(title),
                body=clean_text(body, article_body=True),  # may be "" for video tutorials
                tags=tag_list,
                domain=article_domain(tag_list),
                url=url,
            )
        )
    n_articles = len(docs)

    # 2) Standard responses ("Réponses Types"). Drop empty and exact-duplicate answers.
    seen_answers: set[str] = set()
    dropped_empty = dropped_dup = 0
    rows = src.execute("SELECT id, question, answer, tags FROM rt ORDER BY rowid").fetchall()
    # Numbered RTs first, so that when two answers are identical we keep the numbered one.
    rows.sort(key=lambda r: parse_rt_title(r[1])[0] is None)
    for rt_id, question, answer, tags in rows:
        body = clean_text(answer)
        if not body:
            dropped_empty += 1
            continue
        if body in seen_answers:
            dropped_dup += 1
            continue
        seen_answers.add(body)
        rt_number, title = parse_rt_title(question)
        tag_list = split_tags(tags)
        docs.append(Doc("rt", rt_id, rt_number, title, body, tag_list, rt_domain(tag_list), None))
    src.close()

    stats = BuildStats(
        articles=n_articles,
        standard_responses=len(docs) - n_articles,
        rt_dropped_empty=dropped_empty,
        rt_dropped_duplicate=dropped_dup,
        roaming_rows=len(roaming),
        embedded=False,
    )
    return docs, roaming, stats


def build_index(kb_path: Path, index_dir: Path, embedder: Embedder | None = None) -> BuildStats:
    """Rebuild the whole index from scratch. Pass embedder=None to skip dense vectors."""
    docs, roaming, stats = read_source(kb_path)
    index_dir.mkdir(parents=True, exist_ok=True)
    db_path = index_dir / "index.sqlite3"
    db_path.unlink(missing_ok=True)

    db = sqlite3.connect(db_path)
    db.executescript(SCHEMA)
    db.executemany(
        "INSERT INTO docs (id, source, ref, rt_number, title, body, tags, domain, url)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (i, d.source, d.ref, d.rt_number, d.title, d.body, ", ".join(d.tags), d.domain, d.url)
            for i, d in enumerate(docs, start=1)
        ],
    )
    db.execute("INSERT INTO docs_fts(docs_fts) VALUES ('rebuild')")  # fill FTS from docs
    db.executemany("INSERT INTO roaming VALUES (?, ?, ?)", roaming)

    if embedder is not None:
        vectors = embedder.embed_passages([d.embedding_text() for d in docs])
        np.savez(
            index_dir / "embeddings.npz",
            ids=np.arange(1, len(docs) + 1),
            vectors=vectors,
        )
        db.execute("INSERT INTO meta VALUES ('embed_model', ?)", (embedder.model_name,))
        stats.embedded = True

    db.commit()
    db.close()
    return stats


def known_rt_ids(kb_path: Path) -> set[str]:
    """All RT ObjectIds in the source DB (used to validate the tree overlay)."""
    src = sqlite3.connect(f"file:{kb_path.as_posix()}?mode=ro", uri=True)
    ids = {row[0] for row in src.execute("SELECT id FROM rt")}
    src.close()
    return ids
