"""Retrieval evaluation on hand-written gold queries.

Each query has one or more acceptable "gold" docs (e.g. both RT183 and RT398 answer it).
Metrics:
- Recall@1 / Recall@5: share of queries with a gold doc in the top 1 / top 5.
- MRR@10: mean of 1/rank of the first gold doc (0 if not in the top 10).
Compared configurations (ablation): BM25 only, dense only, hybrid, hybrid + tag boost.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from freeassist.kb.search import Mode, Searcher


@dataclass
class GoldQuery:
    query: str
    source: str
    type: str  # "exact" (codes, names, RT numbers) or "paraphrase" (everyday wording)
    gold: list[str]
    boost: list[str]
    note: str


@dataclass
class Config:
    name: str
    mode: Mode
    use_boost: bool
    rerank: bool = False


CONFIGS = [
    Config("BM25", "bm25", False),
    Config("Dense (e5-small)", "dense", False),
    Config("Hybrid (RRF)", "hybrid", False),
    Config("Hybrid + tag boost", "hybrid", True),
]
RERANK_CONFIG = Config("Hybrid + tag boost + rerank", "hybrid", True, rerank=True)


def load_queries(path: Path) -> list[GoldQuery]:
    queries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            queries.append(
                GoldQuery(
                    query=item["query"],
                    source=item["source"],
                    type=item["type"],
                    gold=item["gold"],
                    boost=item.get("boost", []),
                    note=item.get("note", ""),
                )
            )
    return queries


def first_gold_rank(searcher: Searcher, q: GoldQuery, config: Config) -> int | None:
    boost = tuple(q.boost) if config.use_boost else ()
    hits = searcher.search(
        q.query, q.source, k=10, mode=config.mode, boost_tags=boost, rerank=config.rerank
    )
    for rank, hit in enumerate(hits, start=1):
        if hit.ref in q.gold:
            return rank
    return None


def metrics(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks) or 1
    return {
        "R@1": sum(r is not None and r <= 1 for r in ranks) / n,
        "R@5": sum(r is not None and r <= 5 for r in ranks) / n,
        "MRR@10": sum(1 / r for r in ranks if r is not None) / n,
    }


def run(searcher: Searcher, queries: list[GoldQuery]) -> str:
    """Run every configuration and return a markdown report."""
    n_exact = sum(q.type == "exact" for q in queries)
    n_kb = sum(q.source == "kb" for q in queries)
    summary = (
        f"{len(queries)} hand-written queries: {n_exact} exact-token, "
        f"{len(queries) - n_exact} paraphrase; {n_kb} articles, "
        f"{len(queries) - n_kb} standard responses."
    )
    lines = [
        "# Retrieval evaluation",
        "",
        summary,
        "",
        "| Configuration | R@1 | R@5 | MRR@10 | R@5 exact | R@5 paraphrase | ms/query |",
        "|---|---|---|---|---|---|---|",
    ]
    misses: list[str] = []
    configs = CONFIGS + ([RERANK_CONFIG] if searcher.reranker else [])  # RERANK_MODEL set
    for config in configs:
        start = time.perf_counter()
        ranks = [first_gold_rank(searcher, q, config) for q in queries]
        ms = (time.perf_counter() - start) * 1000 / len(queries)
        overall = metrics(ranks)
        exact = metrics([r for r, q in zip(ranks, queries) if q.type == "exact"])
        para = metrics([r for r, q in zip(ranks, queries) if q.type == "paraphrase"])
        lines.append(
            f"| {config.name} | {overall['R@1']:.2f} | {overall['R@5']:.2f} "
            f"| {overall['MRR@10']:.2f} | {exact['R@5']:.2f} | {para['R@5']:.2f} | {ms:.0f} |"
        )
        if config is CONFIGS[-1]:
            misses = [
                f"- `{q.query}` -> gold rank {r or '>10'} ({q.note})"
                for r, q in zip(ranks, queries)
                if r is None or r > 1
            ]

    lines += ["", f"## Queries not ranked first by '{CONFIGS[-1].name}'", ""]
    lines += misses or ["- none"]
    return "\n".join(lines) + "\n"
