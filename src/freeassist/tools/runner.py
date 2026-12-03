"""Runs tools safely: checks the name, the parameters and the confirmation guard."""

import inspect
from datetime import datetime
from pathlib import Path
from typing import Any

from freeassist.tools import mock  # noqa: F401  (importing it registers the tools)
from freeassist.tools.base import REGISTRY, ToolContext, ToolError, ToolResult
from freeassist.tools.subscribers import Subscriber


class ConfirmationRequired(Exception):
    """A side-effecting tool was called without the advisor's explicit confirmation."""


class ToolRunner:
    def __init__(self, subscriber: Subscriber, index_db: Path, now: datetime | None = None):
        self.ctx = ToolContext(subscriber, index_db, now or datetime.now())

    @staticmethod
    def is_side_effect(name: str) -> bool:
        return name in REGISTRY and REGISTRY[name].side_effect

    def run(
        self, name: str, params: dict[str, Any] | None = None, confirmed: bool = False
    ) -> ToolResult:
        params = params or {}
        spec = REGISTRY.get(name)
        if spec is None:
            return ToolResult("", error=f"outil inconnu : {name}", name=name, params=params)

        # Guard: anything that changes the subscriber's account needs an explicit "yes".
        # Enforced here, in code, so neither the LLM nor a bug in the CLI can bypass it.
        if spec.side_effect and not confirmed:
            raise ConfirmationRequired(name)

        try:
            inspect.signature(spec.fn).bind(self.ctx, **params)  # wrong/missing params?
        except TypeError as exc:
            return ToolResult("", error=f"paramètres invalides : {exc}", name=name, params=params)

        try:
            result = spec.fn(self.ctx, **params)
        except ToolError as exc:  # expected failure, e.g. no mobile line
            result = ToolResult("", error=str(exc))
        result.name, result.params = name, params
        return result
