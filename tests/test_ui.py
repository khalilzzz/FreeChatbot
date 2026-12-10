"""The renderer never crashes, and data like "[XXXX]" is printed as text, not markup."""

import io

from rich.console import Console

from freeassist.assistant import Card
from freeassist.kb.search import Hit
from freeassist.trees.model import ToolCall
from freeassist.ui import render


def rendered(card: Card) -> str:
    out = io.StringIO()
    render(Console(file=out, width=100), card)
    return out.getvalue()


def test_full_card_renders_all_sections():
    rt = Hit(1, "rt", "abc", "RT61", "Défaut de paiement", "Montant [bold] XXXXX €", "", None, 1.0)
    card = Card(
        title="Test",
        ask="Question ?",
        choices="Oui = A · Non = B",
        system=["CRC [38]/min"],
        suggestion="OUI — preuve",
        notes=["note"],
        outcome="conclusion",
        hints=["indice"],
        standard_responses=[rt],
        pending_actions=[ToolCall(type="tool_call", tool="open_ticket", params={"category": "x"})],
        sources=["art.1"],
        copy_text="résumé",
    )
    text = rendered(card)
    for expected in (
        "À DEMANDER",
        "CRC [38]/min",
        "SUGGESTION",
        "CONCLUSION",
        "RT61",
        "Montant [bold] XXXXX €",
        "open_ticket(category=x)",
        "résumé",
    ):
        assert expected in text


def test_streamed_answer_shows_only_cited_standard_responses():
    cited = Hit(1, "rt", "a", "RT1", "Orage", "Débranchez", "", None, 1.0)
    other = Hit(2, "rt", "b", "RT2", "Autre", "Rien", "", None, 1.0)
    card = Card("KB", answer_stream=iter(["- Débrancher ", "[RT1]"]), rt_candidates=[cited, other])
    text = rendered(card)
    assert "RÉPONSE TYPE RT1" in text and "RT2" not in text
