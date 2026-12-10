"""Terminal rendering of a Card with rich.

Same section order every turn, so the advisor's eye learns where to look:
COMPRIS -> À DEMANDER -> SYSTÈME -> SUGGESTION -> NOTE -> CONCLUSION -> RÉPONSE TYPE -> SOURCES.
Dynamic text is wrapped in Text objects, so "[...]" in the data is never read as markup.
"""

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from freeassist.assistant import Card
from freeassist.kb.search import Hit

PLACEHOLDER_RE = r"X{3,}"  # "XXXX" slots the advisor must fill in standard responses


def render(console: Console, card: Card) -> None:
    if card.title:
        console.rule(Text(card.title, style="bold"), align="left")
    if card.message:
        console.print(Text(card.message, style="yellow"))

    if card.answer_stream is not None:
        console.print(Text("RÉPONSE", style="bold magenta"))
        answer = ""
        for token in card.answer_stream:
            answer += token
            console.print(token, end="", markup=False, highlight=False, soft_wrap=True)
        console.print()
        # Only show the standard responses that the answer actually cites.
        for hit in card.rt_candidates:
            if f"[{hit.label}]" in answer:
                console.print(_rt_panel(hit))

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold", no_wrap=True)
    grid.add_column()

    def row(label: str, value: str, style: str = "") -> None:
        grid.add_row(Text(label, style=style or "bold"), Text(value, style=style))

    if card.understood:  # answer to the previous question, as the LLM read it
        row("COMPRIS", card.understood, "magenta")
    if card.ask:
        row("À DEMANDER", f"« {card.ask} »", "bold cyan")
    if card.choices:
        row("", card.choices, "cyan")
    for i, line in enumerate(card.system):
        row("SYSTÈME" if i == 0 else "", line)
    if card.suggestion:
        row("SUGGESTION", card.suggestion, "bold green")
    for i, note in enumerate(card.notes):
        row("NOTE" if i == 0 else "", note, "italic")
    if card.outcome:
        row("CONCLUSION", card.outcome, "bold green")
    for hint in card.hints:
        row("", f"• {hint}")
    if card.ask:
        row("", "[o]ui / [n]on, ou décrivez la réponse de l'abonné", "dim")
    for action in card.pending_actions:  # the CLI asks y/N right after the card
        params = ", ".join(f"{k}={v}" for k, v in action.params.items())
        row("ACTION", f"{action.tool}({params}) — confirmation requise", "bold red")
    if card.sources:
        row("SOURCES", " · ".join(card.sources), "dim")
    if grid.row_count:
        console.print(Panel(grid, border_style="blue"))

    for hit in card.standard_responses:
        console.print(_rt_panel(hit))
    if card.copy_text:
        console.print(Panel(Text(card.copy_text), border_style="green"))


def _rt_panel(hit: Hit) -> Panel:
    body = Text(hit.body)
    body.highlight_regex(PLACEHOLDER_RE, "black on yellow")  # slots to fill before sending
    number = f"{hit.rt_number} — " if hit.rt_number else ""
    title = Text(f"RÉPONSE TYPE {number}{hit.title} (à copier)")
    return Panel(body, title=title, title_align="left", border_style="green")
