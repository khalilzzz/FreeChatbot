"""Orchestrator tests with a scripted fake LLM: routing, extraction, guards, logs."""

import json
from datetime import datetime

import httpx
import openai
import pytest

from freeassist.assistant import Assistant, TurnLogger
from freeassist.config import load_settings
from freeassist.kb.search import Searcher
from freeassist.llm.client import strict_schema
from freeassist.llm.prompts import TurnDecision
from freeassist.tools.subscribers import load_subscribers
from freeassist.trees.model import load_trees
from tests.conftest import FakeEmbedder, FakeLLM

S = load_settings()
TREES, SR_MAP = load_trees(S.trees_path, S.overlay_path)


def make(fake_index_dir, decisions=(), logger=None, subscriber="FBX-0001") -> Assistant:
    assistant = Assistant(
        llm=FakeLLM(decisions),
        searcher=Searcher(fake_index_dir, FakeEmbedder()),
        trees=TREES,
        sr_map=SR_MAP,
        subscribers=load_subscribers(S.subscribers_path),
        index_db=fake_index_dir / "index.sqlite3",
        logger=logger,
        now=datetime(2026, 12, 7, 10),
    )
    if subscriber:
        assistant.load_subscriber(subscriber)
    return assistant


START_FIXED = {"intent": "start_diagnosis", "tree_id": "diag_fixed_001"}


def test_free_text_starts_the_right_tree_with_evidence(fake_index_dir):
    a = make(fake_index_dir, [START_FIXED])
    card = a.handle("il a des coupures le soir et internet rame")
    assert card.ask.startswith("Les indicateurs de synchro")
    assert card.suggestion.startswith("OUI")  # line_metrics found the instability
    assert any("instable" in line for line in card.system)


def test_free_text_answer_is_extracted_then_ticket_waits_for_confirmation(fake_index_dir):
    a = make(
        fake_index_dir,
        [
            START_FIXED,
            {"intent": "answer_current_question", "answer": "yes", "evidence_quote": "CRC"},
            {"intent": "answer_current_question", "answer": "no", "evidence_quote": "toujours"},
        ],
    )
    a.handle("coupures le soir")
    a.handle("oui les CRC explosent")
    card = a.handle("il a tout débranché, ça coupe toujours")
    assert card.outcome.startswith("Probable problème boucle locale")
    assert [p.tool for p in card.pending_actions] == ["open_ticket"]
    assert a.engine.runner.ctx.tickets == []  # nothing until confirmed
    a.confirm(card.pending_actions[0])
    assert "TCK-1001" in a.summary()


def test_yes_no_fast_path_skips_the_llm(fake_index_dir):
    a = make(fake_index_dir, [START_FIXED])
    a.handle("coupures")
    calls = len(a.llm.structured_calls)
    card = a.handle("oui")
    assert len(a.llm.structured_calls) == calls  # no LLM call
    assert card.ask.startswith("Après isolement")


def test_vague_answer_does_not_move_the_tree(fake_index_dir):
    a = make(
        fake_index_dir, [START_FIXED, {"intent": "answer_current_question", "answer": "unknown"}]
    )
    a.handle("coupures")
    card = a.handle("bof, parfois peut-être")
    assert a.session.path == []
    assert "reformulez" in card.message


def test_llm_cannot_invent_a_tree_or_tool(fake_index_dir):
    a = make(
        fake_index_dir,
        [
            {"intent": "start_diagnosis", "tree_id": "diag_invented"},
            {"intent": "run_tool", "tool_name": "format_disk"},
        ],
    )
    for text in ("problème bizarre", "formate le disque"):
        card = a.handle(text)
        assert card.title == "Base de connaissances"  # safe fallback: search the KB
        list(card.answer_stream)
    assert a.session is None


def test_side_effect_tool_requested_by_advisor_is_only_pending(fake_index_dir):
    a = make(fake_index_dir, [{"intent": "run_tool", "tool_name": "schedule_technician"}])
    card = a.handle("planifie un technicien")
    assert [p.tool for p in card.pending_actions] == ["schedule_technician"]
    assert a.engine.runner.ctx.appointments == []


def test_read_only_tool_runs_directly(fake_index_dir):
    a = make(
        fake_index_dir,
        [{"intent": "run_tool", "tool_name": "roaming_tariff", "tool_argument": "Rwanda"}],
    )
    card = a.handle("tarifs au Rwanda ?")
    assert "Rwanda" in card.system[0]
    assert "Internet" in card.copy_text


def test_kb_question_streams_and_logs(fake_index_dir, tmp_path):
    logger = TurnLogger(tmp_path)
    a = make(fake_index_dir, [{"intent": "kb_question", "search_query": "code PUK"}], logger)
    card = a.handle("il a perdu son code PUK")
    assert card.sources and card.sources[0].startswith("art.")
    assert "".join(card.answer_stream).startswith("-")
    record = json.loads(logger.path.read_text(encoding="utf-8").splitlines()[-1])
    assert record["decision"]["intent"] == "kb_question"
    assert "llm_decision" in record["latency_ms"] and record["answer"]


def test_llm_failure_keeps_the_diagnosis_usable(fake_index_dir):
    request = openai.APITimeoutError(request=httpx.Request("POST", "http://llm"))
    a = make(fake_index_dir, [START_FIXED, request])
    a.handle("coupures")
    card = a.handle("il dit que oui je crois")
    assert "répondez « oui » ou « non »" in card.message
    assert a.handle("oui").ask.startswith("Après isolement")  # fast path still works


def test_diagnosis_without_subscriber_asks_to_load_one(fake_index_dir):
    a = make(fake_index_dir, [START_FIXED], subscriber=None)
    assert "/sub" in a.handle("coupures").message


def test_commands(fake_index_dir):
    a = make(fake_index_dir, [START_FIXED])
    assert "FBX-0002" in a.handle("/sub").message
    assert "Julien Petit" in a.handle("/sub fbx-0002").message
    a.handle("coupures")
    assert a.handle("/reset").title == "Réinitialisé" and a.session is None
    assert "Diagnostic : Ligne fixe" in a.handle("/summary").copy_text


def test_decision_schema_is_strict_mode_compatible():
    schema = strict_schema(TurnDecision)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(TurnDecision.model_fields)


@pytest.mark.parametrize("word", ["o", "Oui", "non.", "N"])
def test_fast_path_words(fake_index_dir, word):
    a = make(fake_index_dir, [START_FIXED])
    a.handle("coupures")
    a.handle(word)
    assert len(a.session.path) == 1


def test_answer_intent_without_diagnosis_starts_the_named_tree(fake_index_dir):
    # Seen with Qwen3-8B: intent "answer_current_question" + a valid tree_id, no diagnosis yet.
    a = make(
        fake_index_dir,
        [{"intent": "answer_current_question", "tree_id": "diag_mobile_001", "answer": "yes"}],
        subscriber="MOB-0003",
    )
    card = a.handle("les appels coupent au bout de quelques secondes")
    assert a.session is not None and a.session.tree.id == "diag_mobile_001"
    assert a.session.path == [] and card.ask


def test_previous_turns_reach_the_router_and_reset_with_a_new_call(fake_index_dir):
    kb = {"intent": "kb_question", "search_query": "messagerie vocale"}
    a = make(fake_index_dir, [kb, kb, kb])
    a.handle("comment il consulte sa messagerie vocale ?")
    a.handle("et depuis l'étranger ?")
    assert (
        "comment il consulte sa messagerie vocale ? -> Base de connaissances"
        in (a.llm.structured_calls[1])
    )
    a.load_subscriber("FBX-0002")
    a.handle("autre question")
    assert "Previous turns" not in a.llm.structured_calls[2]


def test_previous_turns_are_hidden_during_a_diagnosis(fake_index_dir):
    yes = {"intent": "answer_current_question", "answer": "yes"}
    a = make(fake_index_dir, [START_FIXED, yes])
    a.handle("coupures le soir")
    a.handle("les compteurs montrent des désynchros")
    assert "Previous turns" not in a.llm.structured_calls[1]


def test_understood_line_and_back_command(fake_index_dir):
    yes = {"intent": "answer_current_question", "answer": "yes", "evidence_quote": "CRC"}
    a = make(fake_index_dir, [START_FIXED, yes])
    a.handle("coupures le soir")
    card = a.handle("les CRC explosent")
    assert card.understood == "OUI — « CRC »"
    card = a.handle("/back")
    assert card.ask.startswith("Les indicateurs de synchro") and a.session.path == []
    assert "Aucune" in a.handle("/back").message


def test_ticket_requested_without_category_still_opens(fake_index_dir):
    a = make(fake_index_dir, [{"intent": "run_tool", "tool_name": "open_ticket"}])
    card = a.handle("ouvre un ticket pour lui")
    assert a.confirm(card.pending_actions[0]).error is None
