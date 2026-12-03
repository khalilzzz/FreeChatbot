"""Pydantic model of diagnoses.json, plus validation.

The trees are checked once at load time, so a broken tree fails at startup and
never in the middle of a live call. The checks are:
- every `next` points to an existing node or outcome;
- each node has exactly one "yes" and one "no" branch;
- there is no cycle, and every node/outcome is reachable from the root;
- every standard_response_ref is mapped (via the overlay) to real RT rows.
"""

import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator


class ToolCall(BaseModel):
    type: Literal["tool_call"]
    tool: str
    params: dict[str, Any] = {}


class AdvisorNote(BaseModel):
    type: Literal["advisor_note"]
    text: str


class StandardResponseRef(BaseModel):
    type: Literal["standard_response_ref"]
    ref: str


# The "type" field tells pydantic which of the 3 action classes to use.
Action = Annotated[ToolCall | AdvisorNote | StandardResponseRef, Field(discriminator="type")]


class Branch(BaseModel):
    id: str
    condition: Literal["yes", "no"]
    next: str
    actions: list[Action] = []
    expected_evidence: list[str] = []
    label: str | None = None  # filled from the overlay for "X or Y?" questions


class Node(BaseModel):
    id: str
    label: str
    question: str
    branches: list[Branch]

    @model_validator(mode="after")
    def one_yes_one_no(self) -> "Node":
        if sorted(b.condition for b in self.branches) != ["no", "yes"]:
            raise ValueError(f"node {self.id} must have exactly one 'yes' and one 'no' branch")
        return self

    def branch(self, condition: str) -> Branch:
        return next(b for b in self.branches if b.condition == condition)


class Outcome(BaseModel):
    id: str
    summary: str
    resolution_hints: list[str] = []


class Entrypoint(BaseModel):
    summary: str
    signals: list[str]


class Diagnosis(BaseModel):
    id: str
    domain: str
    title: str
    entrypoint: Entrypoint
    nodes: list[Node]
    outcomes: list[Outcome]

    @property
    def root(self) -> Node:
        return self.nodes[0]  # implicit in the provided format: the first node is the start

    def node(self, node_id: str) -> Node | None:
        return next((n for n in self.nodes if n.id == node_id), None)

    def outcome(self, outcome_id: str) -> Outcome | None:
        return next((o for o in self.outcomes if o.id == outcome_id), None)

    @model_validator(mode="after")
    def check_graph(self) -> "Diagnosis":
        node_ids = [n.id for n in self.nodes]
        outcome_ids = [o.id for o in self.outcomes]
        all_ids = node_ids + outcome_ids
        if len(set(all_ids)) != len(all_ids):
            raise ValueError(f"{self.id}: duplicate node/outcome ids")
        for node in self.nodes:
            for b in node.branches:
                if b.next not in all_ids:
                    raise ValueError(f"{self.id}: branch {b.id} points to unknown '{b.next}'")

        # Depth-first walk from the root: detects cycles and unreachable items.
        reached: set[str] = set()

        def walk(item_id: str, path: tuple[str, ...]) -> None:
            if item_id in path:
                raise ValueError(f"{self.id}: cycle through {' -> '.join(path + (item_id,))}")
            reached.add(item_id)
            node = self.node(item_id)
            if node:
                for b in node.branches:
                    walk(b.next, path + (item_id,))

        walk(self.root.id, ())
        unreachable = set(all_ids) - reached
        if unreachable:
            raise ValueError(f"{self.id}: unreachable {sorted(unreachable)}")
        return self

    def standard_response_refs(self) -> set[str]:
        return {
            a.ref
            for n in self.nodes
            for b in n.branches
            for a in b.actions
            if isinstance(a, StandardResponseRef)
        }

    def tool_names(self) -> set[str]:
        return {
            a.tool
            for n in self.nodes
            for b in n.branches
            for a in b.actions
            if isinstance(a, ToolCall)
        }


class SRMapping(BaseModel):
    rt_ids: list[str] = Field(min_length=1)
    note: str = ""


class Overlay(BaseModel):
    standard_responses: dict[str, SRMapping]
    branch_labels: dict[str, str] = {}


def load_trees(
    trees_path: Path, overlay_path: Path, known_rt_ids: set[str] | None = None
) -> tuple[dict[str, Diagnosis], dict[str, list[str]]]:
    """Load + validate the trees and the overlay.

    Returns (trees by id, SR ref -> list of RT ids).
    If `known_rt_ids` is given, every mapped RT id must exist in the database.
    """
    raw = json.loads(trees_path.read_text(encoding="utf-8"))
    overlay = Overlay.model_validate_json(overlay_path.read_text(encoding="utf-8"))

    trees: dict[str, Diagnosis] = {}
    for item in raw["diagnoses"]:
        tree = Diagnosis.model_validate(item)
        for node in tree.nodes:
            for b in node.branches:
                b.label = overlay.branch_labels.get(b.id)
        trees[tree.id] = tree

    sr_map = {ref: m.rt_ids for ref, m in overlay.standard_responses.items()}
    for tree in trees.values():
        missing = tree.standard_response_refs() - sr_map.keys()
        if missing:
            raise ValueError(f"{tree.id}: no overlay mapping for {sorted(missing)}")
    if known_rt_ids is not None:
        for ref, ids in sr_map.items():
            unknown = set(ids) - known_rt_ids
            if unknown:
                raise ValueError(f"overlay {ref}: unknown RT ids {sorted(unknown)}")

    unknown_labels = overlay.branch_labels.keys() - {
        b.id for t in trees.values() for n in t.nodes for b in n.branches
    }
    if unknown_labels:
        raise ValueError(f"overlay labels for unknown branches: {sorted(unknown_labels)}")
    return trees, sr_map
