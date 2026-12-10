"""The orchestrator: one advisor message in, one call card out.

Per turn:
1. Slash commands (/reset, /sub, /summary) and plain "oui"/"non" are handled without the LLM.
2. Otherwise ONE structured LLM call returns a TurnDecision (intent + fields).
3. Plain Python executes it: the diagnostic engine, the search, or a tool.
   Side-effecting tools are only returned as pending: the CLI asks the advisor y/N.
"""

import json
import time
import uuid
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from freeassist.kb.search import Hit, Searcher
from freeassist.llm.client import LLM
from freeassist.llm.prompts import ANSWER_SYSTEM, DECISION_SYSTEM, TurnDecision
from freeassist.tools.base import REGISTRY, ToolResult
from freeassist.tools.runner import ToolRunner
from freeassist.tools.subscribers import Subscriber
from freeassist.trees.engine import DiagnosticEngine, DiagnosticSession, NodeView, StepResult
from freeassist.trees.model import Diagnosis, ToolCall

YES_WORDS = {"o", "oui", "y", "yes", "ouais"}
NO_WORDS = {"n", "non", "no"}
# Tools that need one argument from the advisor's message, and its parameter name.
TOOL_ARGUMENT = {
    "roaming_tariff": "country",
    "schedule_technician": "reason",
    "open_ticket": "category",
}
SOURCE_CHARS = 1500  # how much of each source the answering LLM sees
HISTORY_TURNS = 2  # previous turns shown to the router, so follow-ups like "et pour X ?" work


@dataclass
class Card:
    """What the advisor sees after one turn. Rendering is in ui.py."""

    title: str
    message: str | None = None  # info or warning
    ask: str | None = None  # question to ask the subscriber
    choices: str | None = None  # meaning of yes/no for "X or Y?" questions
    system: list[str] = field(default_factory=list)  # tool results
    suggestion: str | None = None
    notes: list[str] = field(default_factory=list)  # advisor notes from the tree
    outcome: str | None = None
    hints: list[str] = field(default_factory=list)
    standard_responses: list[Hit] = field(default_factory=list)  # copy-paste texts
    pending_actions: list[ToolCall] = field(default_factory=list)  # need a y/N
    answer_stream: Iterator[str] | None = None  # streamed KB answer
    rt_candidates: list[Hit] = field(default_factory=list)  # shown if the answer cites them
    copy_text: str | None = None  # plain block to copy (call summary, tariffs)
    sources: list[str] = field(default_factory=list)
    understood: str | None = None  # how the LLM read the advisor's free-text answer


class TurnLogger:
    """One JSON line per turn in logs/: input, decision, latencies, errors."""

    def __init__(self, logs_dir: Path):
        logs_dir.mkdir(parents=True, exist_ok=True)
        self.path = logs_dir / f"session-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
        self.session_id = uuid.uuid4().hex[:8]

    def write(self, record: dict[str, Any]) -> None:
        record = {"session_id": self.session_id, "ts": datetime.now().isoformat(), **record}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


class Assistant:
    def __init__(
        self,
        llm: LLM,
        searcher: Searcher,
        trees: dict[str, Diagnosis],
        sr_map: dict[str, list[str]],
        subscribers: dict[str, Subscriber],
        index_db: Path,
        logger: TurnLogger | None = None,
        now: datetime | None = None,
    ):
        self.llm, self.searcher, self.trees, self.sr_map = llm, searcher, trees, sr_map
        self.subscribers, self.index_db, self.logger, self.now = subscribers, index_db, logger, now
        self.subscriber: Subscriber | None = None
        self.engine: DiagnosticEngine | None = None
        self.session: DiagnosticSession | None = None
        self.past_sessions: list[DiagnosticSession] = []  # for /summary
        self.actions_done: list[ToolResult] = []  # confirmed side effects, for /summary
        self.history: deque[str] = deque(maxlen=HISTORY_TURNS)  # what was asked, what was shown

    # ------------------------------------------------------------------ public API

    def handle(self, text: str) -> Card:
        text = text.strip()
        record: dict[str, Any] = {"input": text, "subscriber": self._sub_id(), "latency_ms": {}}
        start = time.perf_counter()
        try:
            card = self._handle(text, record)
        except Exception as exc:  # noqa: BLE001 -- LLM down, timeout, bad JSON: never crash a call
            record["error"] = f"{type(exc).__name__}: {exc}"
            card = self._error_card(exc)
        record["latency_ms"]["total"] = round((time.perf_counter() - start) * 1000)
        record["card"] = card.title
        # Remember the turn (message + card title) so a follow-up like "et en Corée ?"
        # can be understood. The LLM itself is stateless: all memory lives here, in code.
        if text and not text.startswith("/"):
            self.history.append(f"{text} -> {card.title}")
        if card.answer_stream is not None:
            card.answer_stream = self._log_after_stream(card.answer_stream, record)
        else:
            self._log(record)
        return card

    def confirm(self, action: ToolCall) -> ToolResult:
        """Run a side-effecting action. The CLI calls this only after the advisor said yes."""
        assert self.engine is not None
        result = self.engine.confirm(action)
        if not result.error:
            self.actions_done.append(result)
        self._log(
            {"confirmed_action": action.tool, "params": action.params, "result": result.summary}
        )
        return result

    def load_subscriber(self, sub_id: str) -> Card:
        sub = self.subscribers.get(sub_id.upper())
        if sub is None:
            return Card("Abonné", message=f"Abonné inconnu : {sub_id}. " + self._persona_list())
        self.subscriber = sub
        runner = ToolRunner(sub, self.index_db, now=self.now)
        self.engine = DiagnosticEngine(self.trees, self.sr_map, runner)
        self._end_session()
        self.past_sessions, self.actions_done = [], []
        self.history.clear()  # new subscriber = new call
        equipment = sub.technology or sub.phone or ""
        return Card(
            "Abonné chargé",
            message=f"{sub.name} ({sub.id}) · {sub.offer} · {equipment} · {sub.city}",
        )

    # ------------------------------------------------------------------ routing

    def _handle(self, text: str, record: dict[str, Any]) -> Card:
        if not text:
            return Card("", message="Tapez une question, « oui »/« non », ou /summary.")
        if text.startswith("/"):
            return self._command(text)
        word = text.lower().rstrip(" .!")
        if self._diagnosis_active() and (word in YES_WORDS or word in NO_WORDS):
            record["fast_path"] = True  # no LLM call: instant
            return self._answer("yes" if word in YES_WORDS else "no")

        t = time.perf_counter()
        decision = self.llm.structured(DECISION_SYSTEM, self._decision_context(text), TurnDecision)
        record["latency_ms"]["llm_decision"] = round((time.perf_counter() - t) * 1000)
        record["decision"] = decision.model_dump()
        return self._dispatch(decision, text, record)

    def _dispatch(self, d: TurnDecision, text: str, record: dict[str, Any]) -> Card:
        if d.intent == "answer_current_question" and self._diagnosis_active():
            if d.answer in ("yes", "no"):
                card = self._answer(d.answer)
                # Show what the LLM understood, so the advisor can catch a misread and /back.
                quote = f" — « {d.evidence_quote} »" if d.evidence_quote else ""
                card.understood = f"{'OUI' if d.answer == 'yes' else 'NON'}{quote}"
                return card
            card = self._node_card(self.engine.view(self.session))
            card.message = "Réponse pas tranchée : reformulez la question à l'abonné."
            return card
        # "Answer" with no diagnosis running but a valid tree: the model meant to start it.
        starts = d.intent == "start_diagnosis" or d.intent == "answer_current_question"
        if starts and d.tree_id in self.trees:
            return self._start(d.tree_id)
        if d.intent == "run_tool" and d.tool_name in REGISTRY:
            return self._tool(d.tool_name, d.tool_argument)
        # kb_question, "other", or an invalid tree/tool name: fall back to the knowledge base.
        t = time.perf_counter()
        card = self._kb_answer(d.search_query or text, text)
        record["latency_ms"]["search"] = round((time.perf_counter() - t) * 1000)
        record["retrieved"] = card.sources
        return card

    # ------------------------------------------------------------------ diagnosis

    def _start(self, tree_id: str) -> Card:
        if self.engine is None:
            return Card(
                "Diagnostic",
                message="Chargez d'abord un abonné : /sub <id>. " + self._persona_list(),
            )
        self._end_session()
        self.session, view = self.engine.start(tree_id)
        return self._node_card(view)

    def _answer(self, answer: str) -> Card:
        assert self.engine is not None and self.session is not None
        step = self.engine.answer(self.session, answer)
        card = self._node_card(step.next_view) if step.next_view else self._outcome_card(step)
        card.notes = step.notes + card.notes
        card.standard_responses = self._rt_hits(step.standard_responses)
        card.pending_actions = step.pending_actions
        return card

    def _node_card(self, view: NodeView) -> Card:
        assert self.session is not None
        tree, node = self.session.tree, view.node
        yes, no = node.branch("yes"), node.branch("no")
        card = Card(
            title=f"{tree.title} · question {len(self.session.path) + 1}",
            ask=node.question,
            choices=f"Oui = {yes.label} · Non = {no.label}" if yes.label else None,
        )
        for results in view.evidence.values():
            card.system += [r.summary if not r.error else f"{r.name} : {r.error}" for r in results]
        if view.suggestion:
            proofs = [r.summary for r in view.evidence[view.suggestion] if r.finding]
            card.suggestion = (
                f"{'OUI' if view.suggestion == 'yes' else 'NON'} — {'; '.join(proofs)}"
            )
        return card

    def _outcome_card(self, step: StepResult) -> Card:
        assert self.session is not None and step.outcome is not None
        path = " → ".join(f"{n}:{a}" for n, a in self.session.path)
        return Card(
            title=f"{self.session.tree.title} · conclusion",
            outcome=step.outcome.summary,
            hints=step.outcome.resolution_hints,
            message=f"Parcours : {path}",
        )

    # ------------------------------------------------------------------ tools and KB

    def _tool(self, name: str, argument: str | None) -> Card:
        if self.engine is None:
            return Card("Action", message="Chargez d'abord un abonné : /sub <id>.")
        params = {TOOL_ARGUMENT[name]: argument} if name in TOOL_ARGUMENT and argument else {}
        action = ToolCall(type="tool_call", tool=name, params=params)
        if REGISTRY[name].side_effect:
            return Card("Action à confirmer", pending_actions=[action])
        result = self.engine.runner.run(name, params)
        line = result.summary if not result.error else f"{name} : {result.error}"
        card = Card(f"Outil · {name}", system=[line])
        if result.data.get("tariffs"):
            card.copy_text = result.data["tariffs"]
        return card

    def _kb_answer(self, query: str, raw_text: str) -> Card:
        """Search with the LLM's rewrite AND the advisor's own words (fused), then answer.
        Measured in M5: a rewrite that adds "Freebox" lost the right article; the raw
        words found it first. Fusing both costs one more search (~15 ms)."""
        boost = self.subscriber.boost_tags() if self.subscriber else ()
        alt = (raw_text,) if raw_text != query else ()
        kb = self.searcher.search(query, "kb", k=3, boost_tags=boost, alt_queries=alt)
        rt = self.searcher.search(query, "rt", k=2, boost_tags=boost, alt_queries=alt)
        sources = "\n\n".join(f"[{h.label}] {h.title}\n{h.body[:SOURCE_CHARS]}" for h in kb + rt)
        user = f"Advisor question: {query}\n\nSources:\n{sources}"
        return Card(
            title="Base de connaissances",
            answer_stream=self.llm.stream(ANSWER_SYSTEM, user),
            rt_candidates=rt,
            sources=[h.label for h in kb + rt],
        )

    # ------------------------------------------------------------------ commands

    def _command(self, text: str) -> Card:
        cmd, _, arg = text.partition(" ")
        if cmd == "/reset":
            self._end_session()
            return Card("Réinitialisé", message="Diagnostic terminé. L'abonné reste chargé.")
        if cmd == "/sub":
            return (
                self.load_subscriber(arg.strip())
                if arg.strip()
                else Card("Abonnés", message=self._persona_list())
            )
        if cmd == "/summary":
            return Card("Résumé d'appel (à coller dans le CRM)", copy_text=self.summary())
        if cmd == "/back":
            if self.session is None or not self.session.path:
                return Card("Retour", message="Aucune réponse à annuler.")
            card = self._node_card(self.engine.undo(self.session))
            card.message = "Dernière réponse annulée (les actions déjà confirmées restent faites)."
            return card
        return Card("Commande inconnue", message="Commandes : /sub <id>, /back, /reset, /summary")

    def summary(self) -> str:
        """Deterministic end-of-call note: built from facts, not generated by the LLM."""
        lines = [f"Appel du {datetime.now():%d/%m/%Y %H:%M}"]
        if self.subscriber:
            s = self.subscriber
            lines.append(f"Abonné : {s.name} ({s.id}) — {s.offer}")
        for session in self.past_sessions + ([self.session] if self.session else []):
            lines.append(f"Diagnostic : {session.tree.title}")
            for node_id, answer in session.path:
                node = session.tree.node(node_id)
                label = node.label if node else node_id
                lines.append(f"  - {label} : {'oui' if answer == 'yes' else 'non'}")
            if session.outcome:
                lines.append(f"  Conclusion : {session.outcome.summary}")
            rts = [h.label for h in self._rt_hits(session.standard_responses)]
            if rts:
                lines.append(f"  Réponses types transmises : {', '.join(rts)}")
        for result in self.actions_done:
            lines.append(f"Action : {result.summary}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ helpers

    def _decision_context(self, text: str) -> str:
        parts = ["## Subscriber", self._subscriber_text(), "", "## Diagnostic trees"]
        for t in self.trees.values():
            parts.append(f"- {t.id}: {t.title}. Signals: {'; '.join(t.entrypoint.signals)}")
        if self._diagnosis_active():
            view = self.engine.view(self.session)
            yes, no = view.node.branch("yes"), view.node.branch("no")
            parts += [
                "",
                "## Active diagnosis",
                f"Current question: {view.node.question}",
                f'"yes" means: {yes.label or "oui"}; "no" means: {no.label or "non"}',
            ]
        else:  # say it explicitly: without it, a model may "answer" a question that does not exist
            parts += ["", "## Active diagnosis", "none, so answer_current_question is not possible"]
        parts += ["", "## Tools"]
        for spec in REGISTRY.values():
            arg = f" (argument: {TOOL_ARGUMENT[spec.name]})" if spec.name in TOOL_ARGUMENT else ""
            parts.append(f"- {spec.name}: {spec.description}{arg}")
        # Only outside a diagnosis: there the current question is the context, and older turns
        # made yes/no extraction worse (measured: 3 billing answers flipped).
        if self.history and not self._diagnosis_active():
            parts += ["", "## Previous turns (advisor message -> what the copilot showed)"]
            parts += [f"- {h}" for h in self.history]
        parts += ["", "## Advisor message", text]
        return "\n".join(parts)

    def _subscriber_text(self) -> str:
        s = self.subscriber
        if s is None:
            return "none loaded"
        return f"{s.name}, offer {s.offer}, equipment {s.freebox_model or s.phone}, {s.technology or 'mobile'}"

    def _rt_hits(self, rt_ids: list[str]) -> list[Hit]:
        return [h for h in (self.searcher.get_by_ref(r) for r in rt_ids) if h]

    def _diagnosis_active(self) -> bool:
        return self.session is not None and not self.session.finished

    def _end_session(self) -> None:
        if self.session is not None:
            self.past_sessions.append(self.session)
        self.session = None

    def _persona_list(self) -> str:
        return "Abonnés de démo : " + ", ".join(
            f"{s.id} ({s.offer})" for s in self.subscribers.values()
        )

    def _sub_id(self) -> str | None:
        return self.subscriber.id if self.subscriber else None

    def _error_card(self, exc: Exception) -> Card:
        card = Card("Erreur", message=f"Assistant indisponible ({type(exc).__name__}). Réessayez.")
        if self._diagnosis_active():
            card = self._node_card(self.engine.view(self.session))
            card.message = "LLM indisponible : répondez « oui » ou « non » pour continuer."
        return card

    def _log(self, record: dict[str, Any]) -> None:
        if self.logger:
            self.logger.write(record)

    def _log_after_stream(self, tokens: Iterator[str], record: dict[str, Any]) -> Iterator[str]:
        """Pass tokens through to the UI, then log the full answer once the stream ends."""
        start, parts = time.perf_counter(), []
        try:
            for token in tokens:
                if not parts:  # time to first token: what the advisor feels as latency
                    record["latency_ms"]["llm_answer_first_token"] = round(
                        (time.perf_counter() - start) * 1000
                    )
                parts.append(token)
                yield token
        except Exception as exc:  # noqa: BLE001 -- stream cut mid-answer
            record["error"] = f"{type(exc).__name__}: {exc}"
            yield "\n[Réponse interrompue : LLM indisponible]"
        finally:
            record["answer"] = "".join(parts)
            record["latency_ms"]["llm_answer_stream"] = round((time.perf_counter() - start) * 1000)
            self._log(record)


def create_assistant(
    settings: Any, llm: LLM, searcher: Searcher, logger: TurnLogger | None = None
) -> Assistant:
    """Wire everything together from the settings (used by the CLI and the evals)."""
    from freeassist.kb.build import known_rt_ids
    from freeassist.tools.subscribers import load_subscribers
    from freeassist.trees.model import load_trees

    trees, sr_map = load_trees(
        settings.trees_path, settings.overlay_path, known_rt_ids(settings.kb_path)
    )
    return Assistant(
        llm=llm,
        searcher=searcher,
        trees=trees,
        sr_map=sr_map,
        subscribers=load_subscribers(settings.subscribers_path),
        index_db=settings.index_dir / "index.sqlite3",
        logger=logger,
    )
