"""The scenario file only uses real ids, and the scorer counts passes and failures correctly."""

from freeassist.config import ROOT, load_settings
from freeassist.evaluation.scenarios import RecordingLogger, load_scenarios, play, summarize
from freeassist.tools.base import REGISTRY
from freeassist.tools.subscribers import load_subscribers
from freeassist.trees.model import load_trees
from tests.test_assistant import make

S = load_settings()
SCENARIOS = load_scenarios(ROOT / "eval" / "scenarios.jsonl")


def test_scenario_file_uses_existing_ids():
    trees, _ = load_trees(S.trees_path, S.overlay_path)
    outcomes = {o.id for t in trees.values() for o in t.outcomes}
    subscribers = load_subscribers(S.subscribers_path)
    assert len(SCENARIOS) == 100
    assert len({s["id"] for s in SCENARIOS}) == 100  # ids are unique
    for scenario in SCENARIOS:
        assert scenario["subscriber"] in subscribers
        for turn in scenario["turns"]:
            assert turn.get("tree", next(iter(trees))) in trees
            assert turn.get("outcome", next(iter(outcomes))) in outcomes
            assert turn.get("tool", "open_ticket") in REGISTRY
            assert turn.get("answer", "yes") in ("yes", "no", "unknown")


def test_perfect_llm_passes_and_wrong_answer_fails(fake_index_dir, tmp_path):
    scenario = next(s for s in SCENARIOS if s["id"] == "fixed_provider")
    start = {"intent": "start_diagnosis", "tree_id": "diag_fixed_001"}
    yes = {"intent": "answer_current_question", "answer": "yes"}
    no = {"intent": "answer_current_question", "answer": "no"}

    good = make(fake_index_dir, [start, yes, no], subscriber=None)
    checks = play(good, scenario)
    assert [c.kind for c in checks] == ["route", "extract", "extract", "outcome"]
    assert all(c.ok for c in checks)

    bad = make(fake_index_dir, [start, yes, yes], subscriber=None)
    failed = [c.kind for c in play(bad, scenario) if not c.ok]
    assert failed == ["extract", "outcome"]


def test_kb_turn_checks_retrieval_and_citations(fake_index_dir, tmp_path):
    logger = RecordingLogger(tmp_path)
    a = make(fake_index_dir, [{"intent": "kb_question", "search_query": "code PUK"}], logger)
    a.llm.answer = "- Voir l'Espace Abonné [art.999]"  # cites a source it was not given
    scenario = {
        "id": "kb",
        "subscriber": "MOB-0003",
        "turns": [{"say": "code PUK", "kb": ["art.874", "art.875", "art.929"]}],
    }
    played = play(a, scenario)
    assert {c.kind: c.ok for c in played} == {"route": True, "retrieval": True, "grounding": False}
    summary = summarize("fake", played, logger.records, {"kb": "test"})
    assert summary["first_token_p50_ms"] is not None
    assert summary["splits"] == {"test": "0/1"}  # one failed check fails the scenario
