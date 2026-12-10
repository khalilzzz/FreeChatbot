"""Diagnostic engine: a small state machine that walks one tree.

The engine owns the procedure. The only input it accepts is "yes" or "no" for the
current node, so it can never skip a step or jump to a node that does not follow.
(In M4 the LLM only turns the advisor's free text into that yes/no.)

On entering a node, the engine runs the read-only tools of both branches and
suggests an answer when the evidence points one way. Side-effecting actions
(e.g. open_ticket) are returned as *pending*: the CLI must ask the advisor first.
"""

from dataclasses import dataclass, field
from typing import Literal

from freeassist.tools.base import ToolResult
from freeassist.tools.runner import ToolRunner
from freeassist.trees.model import (
    AdvisorNote,
    Branch,
    Diagnosis,
    Node,
    Outcome,
    StandardResponseRef,
    ToolCall,
)

Answer = Literal["yes", "no"]


@dataclass
class NodeView:
    """Everything the call card needs to display the current question."""

    node: Node
    evidence: dict[Answer, list[ToolResult]]  # read-only tool results, by branch
    suggestion: Answer | None  # what the evidence points to, if it is clear


@dataclass
class StepResult:
    """What happens after the advisor answers a node."""

    branch: Branch
    notes: list[str]  # advisor notes of the chosen branch
    standard_responses: list[str]  # RT ids to show for copy-paste
    pending_actions: list[ToolCall]  # side-effecting tools waiting for confirmation
    next_view: NodeView | None  # next question, or None when an outcome is reached
    outcome: Outcome | None


@dataclass
class DiagnosticSession:
    tree: Diagnosis
    current_id: str
    path: list[tuple[str, Answer]] = field(default_factory=list)  # (node id, answer)
    evidence: dict[str, dict[Answer, list[ToolResult]]] = field(default_factory=dict)
    standard_responses: list[str] = field(default_factory=list)

    @property
    def finished(self) -> bool:
        return self.tree.outcome(self.current_id) is not None

    @property
    def outcome(self) -> Outcome | None:
        return self.tree.outcome(self.current_id)


class DiagnosticEngine:
    def __init__(
        self, trees: dict[str, Diagnosis], sr_map: dict[str, list[str]], runner: ToolRunner
    ):
        self.trees = trees
        self.sr_map = sr_map
        self.runner = runner

    def start(self, tree_id: str) -> tuple[DiagnosticSession, NodeView]:
        tree = self.trees[tree_id]
        session = DiagnosticSession(tree=tree, current_id=tree.root.id)
        return session, self.view(session)

    def view(self, session: DiagnosticSession) -> NodeView:
        node = session.tree.node(session.current_id)
        if node is None:
            raise ValueError("the diagnosis is finished: no current question")
        if node.id not in session.evidence:  # run each node's checks only once
            session.evidence[node.id] = {
                b.condition: [
                    self.runner.run(a.tool, a.params)
                    for a in b.actions
                    if isinstance(a, ToolCall) and not self.runner.is_side_effect(a.tool)
                ]
                for b in node.branches
            }
        evidence = session.evidence[node.id]
        return NodeView(node, evidence, suggest(evidence))

    def answer(self, session: DiagnosticSession, answer: Answer) -> StepResult:
        if answer not in ("yes", "no"):
            raise ValueError(f"answer must be 'yes' or 'no', got {answer!r}")
        node = session.tree.node(session.current_id)
        if node is None:
            raise ValueError("the diagnosis is finished: nothing to answer")

        branch = node.branch(answer)
        session.path.append((node.id, answer))
        session.current_id = branch.next

        notes = [a.text for a in branch.actions if isinstance(a, AdvisorNote)]
        rts = [
            rt_id
            for a in branch.actions
            if isinstance(a, StandardResponseRef)
            for rt_id in self.sr_map[a.ref]
        ]
        session.standard_responses.extend(rts)
        pending = [
            a
            for a in branch.actions
            if isinstance(a, ToolCall) and self.runner.is_side_effect(a.tool)
        ]
        return StepResult(
            branch=branch,
            notes=notes,
            standard_responses=rts,
            pending_actions=pending,
            next_view=None if session.finished else self.view(session),
            outcome=session.outcome,
        )

    def undo(self, session: DiagnosticSession) -> NodeView:
        """Go back one question (the advisor or the LLM got an answer wrong).
        Confirmed side effects (a ticket already opened) are not undone."""
        if not session.path:
            raise ValueError("nothing to undo")
        node_id, answer = session.path.pop()
        branch = session.tree.node(node_id).branch(answer)
        for a in branch.actions:
            if isinstance(a, StandardResponseRef):
                for rt_id in self.sr_map[a.ref]:
                    session.standard_responses.remove(rt_id)
        session.current_id = node_id
        return self.view(session)

    def confirm(self, action: ToolCall) -> ToolResult:
        """Run a pending side-effecting action. Call only after the advisor said yes."""
        return self.runner.run(action.tool, action.params, confirmed=True)


def suggest(evidence: dict[Answer, list[ToolResult]]) -> Answer | None:
    """Suggest a branch when its checks found their pattern and the other branch's did not.

    Mixed or missing evidence -> None: the advisor must ask the subscriber.
    """
    yes = any(r.finding for r in evidence.get("yes", []))
    no = any(r.finding for r in evidence.get("no", []))
    if yes != no:
        return "yes" if yes else "no"
    return None
