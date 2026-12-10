"""Optional cross-encoder reranker (off by default; enable with RERANK_MODEL).

Why: the bi-encoder + BM25 fusion finds the right article for questions worded like its
title, but ranks it too low for questions worded like a subscriber ("volé dans le métro"
-> "perte ou vol de mon téléphone" was 23rd). A cross-encoder reads the question and each
candidate together, so it judges relevance much better, at a cost: one model pass per
candidate. Measured on a laptop CPU (bge-reranker-v2-m3-int8, 30 candidates): ~4 s per
question, R@1 0.61 -> 0.67 on the gold queries. Hence optional, and articles only: on
standard responses it made rankings worse.

Why it stays OFF by default (measured on the school CPU and in the 100-scenario eval):
- ~1.1 s more per knowledge question;
- exact-token queries got worse (R@5 exact 1.00 -> 0.90): it reads meaning, not codes;
- end to end it fixed 1 KB scenario and broke 2, so no net gain.
A GPU, or a reranker fine-tuned on Free's vocabulary, could change that verdict.
"""

from pathlib import Path

from fastembed.rerank.cross_encoder import TextCrossEncoder

DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3-int8"  # multilingual, 0.57 GB


class Reranker:
    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self.model_name = model_name
        self.model = TextCrossEncoder(model_name, cache_dir=str(cache_dir))

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return list(self.model.rerank(query, texts))
