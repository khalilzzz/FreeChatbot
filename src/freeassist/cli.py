"""Command-line entry point: `uv run freeassist <command>`."""

import argparse
import sys
import time

from rich.console import Console
from rich.table import Table

from freeassist.config import ROOT, load_settings

console = Console()


def make_searcher():
    from freeassist.kb.embed import Embedder
    from freeassist.kb.search import Searcher

    s = load_settings()
    if not (s.index_dir / "index.sqlite3").exists():
        sys.exit("No index found. Run `uv run freeassist index` first.")
    with console.status(f"Loading embedding model {s.embed_model}..."):
        embedder = Embedder(s.embed_model, s.model_cache_dir)
    reranker = None
    if s.rerank_model:
        from freeassist.kb.rerank import Reranker

        with console.status(f"Loading reranker {s.rerank_model}..."):
            reranker = Reranker(s.rerank_model, s.model_cache_dir)
    return Searcher(s.index_dir, embedder, reranker)


def cmd_index(_: argparse.Namespace) -> None:
    """Build the search index and check that the diagnostic trees are valid."""
    from freeassist.kb.build import build_index, known_rt_ids
    from freeassist.kb.embed import Embedder
    from freeassist.trees.model import load_trees

    s = load_settings()
    trees, sr_map = load_trees(s.trees_path, s.overlay_path, known_rt_ids(s.kb_path))
    console.print(f"[green]✓[/] {len(trees)} diagnostic trees valid, {len(sr_map)} SR refs mapped")

    start = time.perf_counter()
    with console.status(f"Loading embedding model {s.embed_model}..."):
        embedder = Embedder(s.embed_model, s.model_cache_dir)
    with console.status("Cleaning, indexing and embedding documents..."):
        stats = build_index(s.kb_path, s.index_dir, embedder)
    elapsed = time.perf_counter() - start

    console.print(
        f"[green]✓[/] Index built in {elapsed:.0f}s -> {s.index_dir}\n"
        f"  articles            : {stats.articles}\n"
        f"  standard responses  : {stats.standard_responses} "
        f"(dropped {stats.rt_dropped_empty} empty, {stats.rt_dropped_duplicate} duplicates)\n"
        f"  roaming tariff rows : {stats.roaming_rows}"
    )


def cmd_search(args: argparse.Namespace) -> None:
    """Debug view of the retriever: top articles and top standard responses."""
    searcher = make_searcher()
    boost = tuple(args.boost or ())
    for source, k, name in (("kb", args.k, "Articles"), ("rt", args.k, "Réponses types")):
        table = Table(title=f"{name} — {args.mode}", title_justify="left")
        for col in ("#", "ref", "title", "tags", "score"):
            table.add_column(col)
        for rank, hit in enumerate(searcher.search(args.query, source, k, args.mode, boost), 1):
            table.add_row(str(rank), hit.label, hit.title[:70], hit.tags[:40], f"{hit.score:.4f}")
        console.print(table)


def cmd_chat(args: argparse.Namespace) -> None:
    """Interactive copilot for a live call."""
    from rich.prompt import Confirm

    from freeassist.assistant import TurnLogger, create_assistant
    from freeassist.llm.client import LLM
    from freeassist.ui import render

    s = load_settings()
    if not s.llm_model:
        sys.exit(
            "Set LLM_MODEL (and LLM_BASE_URL / LLM_API_KEY) to any OpenAI-compatible endpoint. "
            "See README.md."
        )
    llm = LLM(s.llm_base_url, s.llm_api_key, s.llm_model)
    assistant = create_assistant(s, llm, make_searcher(), TurnLogger(ROOT / "logs"))

    console.print(
        f"[bold]freeassist[/] — copilote support Free · modèle [cyan]{s.llm_model}[/]\n"
        "Commandes : /sub <id> · /back · /reset · /summary · quit"
    )
    first = assistant.handle(f"/sub {args.subscriber}" if args.subscriber else "/sub")
    render(console, first)

    while True:
        try:
            text = console.input("\n[bold blue]conseiller>[/] ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip().lower() in {"quit", "exit", "q"}:
            break
        card = assistant.handle(text)
        render(console, card)
        for action in card.pending_actions:  # side effects: always ask the advisor first
            params = ", ".join(f"{k}={v}" for k, v in action.params.items())
            if Confirm.ask(f"Exécuter [bold]{action.tool}[/]({params}) ?", default=False):
                result = assistant.confirm(action)
                console.print(
                    f"[green]✓[/] {result.summary}"
                    if not result.error
                    else f"[red]✗ {result.error}[/]"
                )
            else:
                console.print("[dim]Action annulée.[/]")


def cmd_eval(args: argparse.Namespace) -> None:
    if args.suite == "scenarios":
        return eval_scenarios()
    from freeassist.evaluation import retrieval

    searcher = make_searcher()
    queries = retrieval.load_queries(ROOT / "eval" / "retrieval_queries.jsonl")
    report = retrieval.run(searcher, queries)
    out = ROOT / "eval" / "reports" / "retrieval.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    console.print(report)
    console.print(f"[green]✓[/] report written to {out}")


def eval_scenarios() -> None:
    """Play eval/scenarios.jsonl against LLM_MODEL, save its JSON, rebuild the comparison table."""
    import json
    import re

    from freeassist.assistant import create_assistant
    from freeassist.evaluation import scenarios
    from freeassist.llm.client import LLM

    s = load_settings()
    if not s.llm_model:
        sys.exit("Set LLM_MODEL (and LLM_BASE_URL / LLM_API_KEY) first. See README.md.")
    logger = scenarios.RecordingLogger(ROOT / "logs")
    llm = LLM(s.llm_base_url, s.llm_api_key, s.llm_model)
    assistant = create_assistant(s, llm, make_searcher(), logger)
    items = scenarios.load_scenarios(ROOT / "eval" / "scenarios.jsonl")
    name = s.llm_model + ("+rerank" if s.rerank_model else "")  # one report row per setup
    with console.status(f"Playing {len(items)} scenarios with {name}..."):
        result = scenarios.run(assistant, logger, items, name)

    out_dir = ROOT / "eval" / "reports" / "scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w.-]+", "_", name)
    (out_dir / f"{slug}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    results = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(out_dir.glob("*.json"))]
    report = scenarios.report(results)
    (ROOT / "eval" / "reports" / "scenarios.md").write_text(report, encoding="utf-8")
    console.print(report)
    console.print("[green]✓[/] report written to eval/reports/scenarios.md")


def main() -> None:
    # Emoji and accents in the data crash the default Windows console encoding (cp1252).
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="freeassist", description="Free support copilot CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="build the local search index").set_defaults(func=cmd_index)

    p = sub.add_parser("search", help="query the knowledge base (debug view)")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5, help="results per source (default 5)")
    p.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    p.add_argument("--boost", action="append", help="tag to boost, e.g. 'Freebox Pop'")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("chat", help="interactive copilot (needs LLM_* settings)")
    p.add_argument("--subscriber", help="demo subscriber id, e.g. FBX-0001")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("eval", help="run an offline evaluation")
    p.add_argument("suite", choices=["retrieval", "scenarios"])
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
