"""End-to-end scenario evaluation: scripted advisor conversations played against a real LLM.

Each scenario is a short call (eval/scenarios.jsonl). The first 15 ("dev") were used to find and
fix bugs; "test" ones were written afterwards and never used to tune anything; "hard" ones
are traps (subscriber wording, indirect answers, follow-ups) written after manual testing
showed the first two sets were too easy. Each turn says what the advisor types and what
should happen. We check what the advisor would SEE (tree started, branch taken,
tool run, sources found), not the raw LLM output, so the code's safety nets count too.

Checks, one per turn:
- route:   "tree" (right tree started), "tool" (right tool run or pending), "kb" (KB answer)
- extract: "answer" (free text mapped to yes / no / unknown on the current question)
- outcome: "outcome" (right conclusion reached, and "pending" action proposed if given)
KB turns also measure retrieval (a gold source among the retrieved ones) and grounding
(every [citation] in the answer is one of the retrieved sources).

One JSON file per model in eval/reports/scenarios/, then one markdown table for all models,
so models can be run one after the other (or on different machines) and compared.
"""

import json
import re
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from freeassist.assistant import Assistant, TurnLogger

# A bracketed link ([https://...] or [www....]) copied from a source is not a citation.
CITATION_RE = re.compile(r"\[(?!https?://|www\.)([^\]]+)\]")
NO_ANSWER = "Aucune procédure trouvée"
SPLITS = ("dev", "test", "hard")


class RecordingLogger(TurnLogger):
    """Writes the usual JSONL log and keeps the records in memory for the latency stats."""

    def __init__(self, logs_dir: Path):
        super().__init__(logs_dir)
        self.records: list[dict[str, Any]] = []

    def write(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        super().write(record)


@dataclass
class Check:
    scenario: str
    say: str
    kind: str  # route | extract | outcome | retrieval | grounding
    ok: bool
    detail: str


def load_scenarios(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def play(assistant: Assistant, scenario: dict[str, Any]) -> list[Check]:
    """Play one scenario from a fresh subscriber load and return every check."""
    assistant.load_subscriber(scenario["subscriber"])
    checks: list[Check] = []
    for turn in scenario["turns"]:
        say = turn["say"]
        steps_before = len(assistant.session.path) if assistant.session else 0
        card = assistant.handle(say)
        answer = "".join(card.answer_stream) if card.answer_stream is not None else ""

        def check(kind: str, ok: bool, detail: str, say: str = say) -> None:
            checks.append(Check(scenario["id"], say, kind, ok, detail))

        session = assistant.session
        if "tree" in turn:
            got = session.tree.id if session else None
            check("route", got == turn["tree"] and not session.path, f"tree={got}")
        if "answer" in turn:
            path = session.path if session else []
            moved = len(path) == steps_before + 1
            got = path[-1][1] if moved else "unknown"  # no step taken = treated as unknown
            check("extract", got == turn["answer"], f"answer={got}")
        if "outcome" in turn:
            got = session.outcome.id if session and session.outcome else None
            pending = [p.tool for p in card.pending_actions]
            ok = got == turn["outcome"] and ("pending" not in turn or turn["pending"] in pending)
            check("outcome", ok, f"outcome={got} pending={pending}")
        if "tool" in turn:
            name = turn["tool"]
            ran = card.title == f"Outil · {name}"
            proposed = name in [p.tool for p in card.pending_actions]
            text = " ".join(card.system)
            ok = (ran or proposed) and turn.get("contains", "") in text
            check("route", ok, f"card={card.title} system={text[:80]}")
        if "kb" in turn:
            check("route", card.title == "Base de connaissances", f"card={card.title}")
            gold = set(turn["kb"]) & set(card.sources)
            check("retrieval", bool(gold), f"retrieved={card.sources}")
            cited = CITATION_RE.findall(answer)
            grounded = answer.strip().startswith(NO_ANSWER) or (
                bool(cited) and set(cited) <= set(card.sources)
            )
            check("grounding", grounded, f"cited={sorted(set(cited))}")
    return checks


def summarize(
    model: str,
    checks: list[Check],
    records: list[dict[str, Any]],
    split_of: dict[str, str] | None = None,
) -> dict[str, Any]:
    def rate(kind: str) -> str:
        subset = [c.ok for c in checks if c.kind == kind]
        return f"{sum(subset)}/{len(subset)}"

    by_scenario: dict[str, bool] = {}
    for c in checks:
        by_scenario[c.scenario] = by_scenario.get(c.scenario, True) and c.ok
    decision = [
        r["latency_ms"]["llm_decision"]
        for r in records
        if "llm_decision" in r.get("latency_ms", {})
    ]
    first = [
        r["latency_ms"]["llm_answer_first_token"]
        for r in records
        if "llm_answer_first_token" in r.get("latency_ms", {})
    ]
    return {
        "model": model,
        "date": f"{datetime.now():%Y-%m-%d %H:%M}",
        "scenarios": f"{sum(by_scenario.values())}/{len(by_scenario)}",
        # passed/total per set: "dev" (used to fix bugs), "test" (held-out), "hard" (traps)
        "splits": {
            name: f"{sum(by_scenario[i] for i in ids)}/{len(ids)}"
            for name in SPLITS
            if (ids := [i for i in by_scenario if (split_of or {}).get(i, "dev") == name])
        },
        "route": rate("route"),
        "extract": rate("extract"),
        "outcome": rate("outcome"),
        "retrieval": rate("retrieval"),
        "grounding": rate("grounding"),
        "decision_p50_ms": round(statistics.median(decision)) if decision else None,
        "decision_max_ms": max(decision) if decision else None,
        "first_token_p50_ms": round(statistics.median(first)) if first else None,
        "errors": sum("error" in r for r in records),
        "failures": [asdict(c) for c in checks if not c.ok],
    }


def report(results: list[dict[str, Any]]) -> str:
    """One comparison table for every model run so far, then the failed checks per model."""
    lines = [
        "# End-to-end scenario evaluation",
        "",
        (
            "Scripted advisor calls (eval/scenarios.jsonl) played against each model. "
            "Counts are passed/total checks. Latency is measured on the LLM server used for the run."
        ),
        "",
        (
            "| Model | Scenarios fully passed | Dev | Held-out test | Hard | Routing | Yes/no extraction | Conclusion | "
            "KB gold retrieved | Citations valid | Decision p50 / max (ms) | First token p50 (ms) "
            "| Errors |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['model']} | {r['scenarios']} | {' | '.join(r.get('splits', {}).get(s, '-') for s in SPLITS)} | {r['route']} | {r['extract']} | {r['outcome']} "
            f"| {r['retrieval']} | {r['grounding']} | {r['decision_p50_ms']} / "
            f"{r['decision_max_ms']} | {r['first_token_p50_ms']} | {r['errors']} |"
        )
    for r in results:
        lines += ["", f"## Failed checks: {r['model']} ({r['date']})", ""]
        lines += [
            f"- `{f['scenario']}` {f['kind']}: « {f['say']} » -> {f['detail']}"
            for f in r["failures"]
        ] or ["- none"]
    return "\n".join(lines) + "\n"


def run(
    assistant: Assistant, logger: RecordingLogger, scenarios: list[dict[str, Any]], model: str
) -> dict[str, Any]:
    checks = [c for s in scenarios for c in play(assistant, s)]
    split_of = {s["id"]: s.get("split", "dev") for s in scenarios}
    return summarize(model, checks, logger.records, split_of)
