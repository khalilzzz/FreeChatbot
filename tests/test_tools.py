import inspect
from datetime import datetime

import pytest

from freeassist.config import load_settings
from freeassist.kb.build import build_index
from freeassist.tools.base import REGISTRY
from freeassist.tools.runner import ConfirmationRequired, ToolRunner
from freeassist.tools.subscribers import load_subscribers
from freeassist.trees.model import ToolCall, load_trees

S = load_settings()
SUBSCRIBERS = load_subscribers(S.subscribers_path)
MONDAY = datetime(2026, 12, 7, 10, 0)


@pytest.fixture(scope="module")
def index_db(tmp_path_factory):
    index_dir = tmp_path_factory.mktemp("index")
    build_index(S.kb_path, index_dir, embedder=None)  # no embeddings needed for tools
    return index_dir / "index.sqlite3"


def runner(subscriber_id: str, index_db) -> ToolRunner:
    return ToolRunner(SUBSCRIBERS[subscriber_id], index_db, now=MONDAY)


def test_every_tree_tool_exists_and_accepts_the_tree_params():
    trees, _ = load_trees(S.trees_path, S.overlay_path)
    calls = [
        a
        for t in trees.values()
        for n in t.nodes
        for b in n.branches
        for a in b.actions
        if isinstance(a, ToolCall)
    ]
    assert len({c.tool for c in calls}) == 13
    for call in calls:
        spec = REGISTRY[call.tool]
        inspect.signature(spec.fn).bind(object(), **call.params)  # raises if params mismatch


def test_side_effect_needs_confirmation(index_db):
    r = runner("FBX-0001", index_db)
    with pytest.raises(ConfirmationRequired):
        r.run("open_ticket", {"category": "access_line_instability"})
    assert r.ctx.tickets == []  # nothing happened

    result = r.run("open_ticket", {"category": "access_line_instability"}, confirmed=True)
    assert result.data["id"] == "TCK-1001"
    assert len(r.ctx.tickets) == 1


def test_read_only_tool_needs_no_confirmation(index_db):
    result = runner("FBX-0001", index_db).run("line_metrics", {"window_minutes": 120})
    assert result.finding is True and result.error is None
    assert "instable" in result.summary


def test_unknown_tool_and_bad_params_return_errors(index_db):
    r = runner("FBX-0001", index_db)
    assert "inconnu" in r.run("format_disk").error
    assert "invalides" in r.run("line_metrics", {"colour": "red"}).error


def test_tool_on_wrong_line_type_fails_gracefully(index_db):
    result = runner("MOB-0003", index_db).run("line_metrics")
    assert result.error == "aucune ligne fixe pour cet abonné"


def test_schedule_technician_skips_weekend_and_states_policy(index_db):
    friday = datetime(2026, 12, 11, 10, 0)
    r = ToolRunner(SUBSCRIBERS["FBX-0001"], index_db, now=friday)
    result = r.run("schedule_technician", {"reason": "ligne instable"}, confirmed=True)
    assert result.data["slot"].startswith("14/12/2026")  # Sunday -> Monday
    assert "8 h avant" in result.summary


def test_roaming_tariff_uses_the_subscribers_plan(index_db):
    result = runner("MOB-0004", index_db).run("roaming_tariff", {"country": "rwanda"})
    assert result.params == {"country": "rwanda"}
    assert "serie_free" in result.summary  # inferred from the "Série Free" offer
    assert "Internet" in result.data["tariffs"]
    assert runner("MOB-0004", index_db).run("roaming_tariff", {"country": "Atlantis"}).error
    accented = runner("MOB-0004", index_db).run("roaming_tariff", {"country": "États-Unis"})
    assert accented.summary.startswith("Tarifs depuis Etats-Unis")
