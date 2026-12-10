"""The diagnostic state machine works end to end without any LLM."""

import itertools
from datetime import datetime

import pytest

from freeassist.config import load_settings
from freeassist.kb.build import build_index
from freeassist.tools.runner import ToolRunner
from freeassist.tools.subscribers import load_subscribers
from freeassist.trees.engine import DiagnosticEngine
from freeassist.trees.model import load_trees

S = load_settings()
TREES, SR_MAP = load_trees(S.trees_path, S.overlay_path)
SUBSCRIBERS = load_subscribers(S.subscribers_path)


@pytest.fixture(scope="module")
def index_db(tmp_path_factory):
    index_dir = tmp_path_factory.mktemp("index")
    build_index(S.kb_path, index_dir, embedder=None)
    return index_dir / "index.sqlite3"


def engine_for(subscriber_id: str, index_db) -> DiagnosticEngine:
    runner = ToolRunner(SUBSCRIBERS[subscriber_id], index_db, now=datetime(2026, 12, 7, 10))
    return DiagnosticEngine(TREES, SR_MAP, runner)


def test_unstable_line_goes_to_ticket_after_confirmation(index_db):
    engine = engine_for("FBX-0001", index_db)
    session, view = engine.start("diag_fixed_001")
    assert view.node.id == "fixed_n1"
    assert view.suggestion == "yes"  # line_metrics found CRC spikes and resyncs

    step = engine.answer(session, "yes")
    assert step.next_view.node.id == "fixed_n2"
    assert step.next_view.suggestion is None  # nothing to measure: ask the subscriber

    step = engine.answer(session, "no")  # isolation did not help
    assert step.outcome.id == "fixed_outcome_provider_issue"
    assert [a.tool for a in step.pending_actions] == ["open_ticket"]
    assert engine.runner.ctx.tickets == []  # not run until the advisor confirms

    result = engine.confirm(step.pending_actions[0])
    assert result.data["category"] == "access_line_instability"
    assert session.path == [("fixed_n1", "yes"), ("fixed_n2", "no")]


def test_wifi_only_problem_suggests_no_and_gives_the_wifi_rt(index_db):
    engine = engine_for("FBX-0002", index_db)
    session, view = engine.start("diag_fixed_001")
    assert view.suggestion == "no"  # line stable, only Wi-Fi speed tests are slow

    engine.answer(session, "no")
    step = engine.answer(session, "no")  # Ethernet is fine
    assert step.outcome.id == "fixed_outcome_lan_wifi_issue"
    assert step.standard_responses == SR_MAP["SR_FIXED_WIFI_OPTIMIZATION"]


def test_volte_persona(index_db):
    engine = engine_for("MOB-0003", index_db)
    session, view = engine.start("diag_mobile_001")
    assert view.suggestion is None  # no incident nearby: ask if it happens everywhere
    step = engine.answer(session, "no")
    assert step.next_view.node.id == "mob_n3"
    assert step.next_view.suggestion == "yes"  # VoLTE is not provisioned


def test_billing_persona(index_db):
    engine = engine_for("FBX-0005", index_db)
    session, view = engine.start("diag_billing_001")
    assert view.suggestion == "yes"  # debit rejected in the back-office
    assert view.node.branch("yes").label == "Rejet confirmé côté back-office"
    step = engine.answer(session, "yes")
    assert step.next_view.suggestion == "yes"  # suspension for unpaid bill


@pytest.mark.parametrize("tree_id", sorted(TREES))
@pytest.mark.parametrize("answers", list(itertools.product(["yes", "no"], repeat=2)))
def test_every_path_reaches_an_outcome(index_db, tree_id, answers):
    engine = engine_for("FBX-0001", index_db)  # tools may error for this persona: still fine
    session, _ = engine.start(tree_id)
    for answer in answers:
        engine.answer(session, answer)
    assert session.finished and session.outcome is not None
    with pytest.raises(ValueError):
        engine.answer(session, "yes")  # cannot go past an outcome


def test_invalid_answer_is_rejected(index_db):
    engine = engine_for("FBX-0001", index_db)
    session, _ = engine.start("diag_fixed_001")
    with pytest.raises(ValueError):
        engine.answer(session, "maybe")
    assert session.path == []


def test_undo_goes_back_one_question_and_drops_its_standard_responses(index_db):
    engine = engine_for("FBX-0002", index_db)
    session, _ = engine.start("diag_fixed_001")
    engine.answer(session, "no")
    engine.answer(session, "no")  # outcome: Wi-Fi, with the Wi-Fi RT
    view = engine.undo(session)
    assert view.node.id == "fixed_n3" and session.path == [("fixed_n1", "no")]
    assert not session.finished
    assert session.standard_responses == []
    engine.undo(session)
    with pytest.raises(ValueError):
        engine.undo(session)
