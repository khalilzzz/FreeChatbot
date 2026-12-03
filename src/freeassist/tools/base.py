"""Tool registry: every tool is a plain function registered with the @tool decorator."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from freeassist.tools.subscribers import Subscriber


@dataclass
class ToolResult:
    summary: str  # one French line, shown to the advisor
    data: dict[str, Any] = field(default_factory=dict)
    # Did the tool find the pattern that its tree branch expects (`expected_evidence`)?
    # True/False for diagnostic checks, None for tools that are not checks (tickets...).
    finding: bool | None = None
    error: str | None = None
    name: str = ""  # filled by the runner
    params: dict[str, Any] = field(default_factory=dict)  # filled by the runner


class ToolError(Exception):
    """Raised by a tool when it cannot run (e.g. no fixed line for this subscriber)."""


@dataclass
class ToolContext:
    """What a tool can see: the subscriber, the in-memory back-office, the clock."""

    subscriber: Subscriber
    index_db: Path  # for the roaming tariff table
    now: datetime
    tickets: list[dict[str, Any]] = field(default_factory=list)
    appointments: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ToolSpec:
    name: str
    description: str  # English, for the advisor's /help and for the LLM later
    side_effect: bool  # True = changes something: needs the advisor's confirmation
    fn: Callable[..., ToolResult]


REGISTRY: dict[str, ToolSpec] = {}


def tool(description: str, side_effect: bool = False):
    """Register a function as a tool. Its name is the function name."""

    def register(fn: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
        REGISTRY[fn.__name__] = ToolSpec(fn.__name__, description, side_effect, fn)
        return fn

    return register
