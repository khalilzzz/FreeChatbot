"""Builds the index WITHOUT embeddings (fast, no model download) into a temp folder."""

import sqlite3

import pytest

from freeassist.config import load_settings
from freeassist.kb.build import build_index
from freeassist.trees.model import load_trees

S = load_settings()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    index_dir = tmp_path_factory.mktemp("index")
    stats = build_index(S.kb_path, index_dir, embedder=None)
    db = sqlite3.connect(index_dir / "index.sqlite3")
    yield stats, db
    db.close()


def test_counts(built):
    stats, db = built
    assert stats.articles == 1055  # 1301 rows - 246 roaming pages
    assert stats.rt_dropped_empty == 1
    assert stats.standard_responses == 483 - 1 - stats.rt_dropped_duplicate
    assert stats.roaming_rows == 246 * 3
    assert db.execute("SELECT count(*) FROM docs").fetchone()[0] == 1055 + stats.standard_responses


def test_roaming_table(built):
    _, db = built
    plans = {p for (p,) in db.execute("SELECT plan FROM roaming WHERE country = 'Rwanda'")}
    assert plans == {"forfait_2e", "serie_free", "free_5g"}
    (tariffs,) = db.execute(
        "SELECT tariffs FROM roaming WHERE country = 'Rwanda' AND plan = 'forfait_2e'"
    ).fetchone()
    assert "Internet : 9,70€/Mo" in tariffs


def test_bm25_finds_display_error_article(built):
    _, db = built
    rows = db.execute(
        "SELECT d.title FROM docs_fts JOIN docs d ON d.id = docs_fts.rowid"
        " WHERE docs_fts MATCH ? ORDER BY bm25(docs_fts) LIMIT 5",
        ('"etape 2" bloquee',),  # no accents on purpose: remove_diacritics handles it
    ).fetchall()
    assert any("Étape 2" in title for (title,) in rows)


def test_rt_numbers_are_extracted(built):
    _, db = built
    (title,) = db.execute("SELECT title FROM docs WHERE rt_number = 'RT242'").fetchone()
    assert title.startswith("Pertes de synchro")


def test_overlay_rts_survive_deduplication(built):
    _, db = built
    _, sr_map = load_trees(S.trees_path, S.overlay_path)
    indexed = {ref for (ref,) in db.execute("SELECT ref FROM docs WHERE source = 'rt'")}
    for ref, rt_ids in sr_map.items():
        assert set(rt_ids) <= indexed, ref
