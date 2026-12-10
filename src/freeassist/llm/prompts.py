"""Prompts and the structured decision schema.

Prompts are in English (project rule); everything shown to the advisor is in French.
"""

from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal["answer_current_question", "start_diagnosis", "run_tool", "kb_question", "other"]


class TurnDecision(BaseModel):
    """The single structured LLM output of each turn. Code then acts on it."""

    intent: Intent
    tree_id: str | None = Field(None, description="For start_diagnosis: id of a listed tree.")
    answer: Literal["yes", "no", "unknown"] | None = Field(
        None, description="For answer_current_question: yes/no only if clear, else unknown."
    )
    evidence_quote: str | None = Field(
        None, description="Words of the advisor's message that justify the answer."
    )
    search_query: str | None = Field(
        None, description="For kb_question: short French search query with the key terms."
    )
    tool_name: str | None = Field(None, description="For run_tool: a listed tool name.")
    tool_argument: str | None = Field(
        None, description="For run_tool, if the tool needs one (country, reason or category)."
    )


DECISION_SYSTEM = """\
You are the routing step of a copilot used by Free (French ISP) support advisors during \
live phone calls. The advisor types short notes in French. Read the advisor's message \
and fill the JSON decision.

Intents:
- "answer_current_question": a diagnosis is active and the message reports the \
subscriber's answer to the CURRENT question. Set answer to "yes" or "no" only if the \
message clearly answers that question; otherwise "unknown". Put the decisive words in \
evidence_quote. Decide with the meaning given for yes and no, not with the words of the question.
- "start_diagnosis": the message describes a problem that matches one of the diagnostic \
trees. Set tree_id.
- "run_tool": the advisor asks for an action or a check from the tool list. Set \
tool_name, and tool_argument if the tool needs one. Prices abroad (roaming) for a \
country are only available through the roaming_tariff tool, not in the knowledge base.
- "kb_question": the advisor needs information or a procedure. Set search_query.
- "other": anything else.

Previous turns, when given, are only context: use them to understand a short follow-up \
that only names a new country, device or service, but decide for the current message.

Leave the fields that do not apply to the chosen intent null. Never invent a tree_id or \
a tool_name that is not listed."""


ANSWER_SYSTEM = """\
You help a Free support advisor during a live phone call. Answer in French, using ONLY \
the sources given.

Format: at most 5 short bullet points that the advisor can act on or say to the \
subscriber. End each bullet with its source in brackets, e.g. [art.307] or [RT138].
If the sources do not answer the question, reply exactly "Aucune procédure trouvée dans \
la base." followed by one bullet on what to check.
Never invent prices, delays, phone numbers or links that are not in the sources."""
