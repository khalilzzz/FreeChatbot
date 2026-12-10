"""Search plumbing tests. A tiny fake embedder replaces the real model (no download, fast)."""

import pytest

from freeassist.kb.search import Searcher, fts_query
from tests.conftest import FakeEmbedder


@pytest.fixture(scope="module")
def searcher(fake_index_dir):
    return Searcher(fake_index_dir, FakeEmbedder())


def test_fts_query_is_safe_and_prefixes_long_words():
    assert fts_query("Le débit, 88:88 SFP+ prélevée") == '"débit" OR "88" OR "sfp" OR "prélev"*'
    assert fts_query("le la de") == ""  # only stopwords


def test_rt_number_is_pinned_first(searcher):
    hits = searcher.search("RT245 ticket", "rt", k=3)
    assert hits[0].rt_number == "RT245"


def test_sources_are_ranked_separately(searcher):
    assert all(h.source == "kb" for h in searcher.search("wifi", "kb"))
    assert all(h.source == "rt" for h in searcher.search("wifi", "rt"))


def test_tag_boost_picks_the_subscribers_freebox(searcher):
    # 7 articles are titled "Améliorer mon Wi-Fi", one per Freebox model.
    hits = searcher.search("Améliorer mon Wi-Fi", "kb", k=1, boost_tags=("Freebox Delta",))
    assert hits[0].title == "Améliorer mon Wi-Fi"
    assert "Freebox Delta" in hits[0].tags


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_all_modes_return_results(searcher, mode):
    assert searcher.search("facture impayée", "kb", k=3, mode=mode)


def test_alt_queries_are_fused_with_the_main_query(searcher):
    alone = {h.ref for h in searcher.search("code PUK", "kb", k=10)}
    fused = {h.ref for h in searcher.search("zzz", "kb", k=10, alt_queries=("code PUK",))}
    assert alone & fused  # the alternative wording still brings its documents


class ReverseScorer:
    """Fake cross-encoder: scores candidates in reverse order, so its effect is visible."""

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [float(i) for i in range(len(texts))]


def test_reranker_reorders_articles_only(fake_index_dir, searcher):
    reranked = Searcher(fake_index_dir, FakeEmbedder(), reranker=ReverseScorer())
    plain = searcher.search("facture impayée", "kb", k=30)
    assert reranked.search("facture impayée", "kb", k=1)[0].ref == plain[-1].ref
    assert reranked.search("facture impayée", "kb", k=1, rerank=False)[0].ref == plain[0].ref
    assert reranked.search("wifi", "rt", k=3) == searcher.search("wifi", "rt", k=3)
