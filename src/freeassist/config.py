"""Central settings: file paths and environment variables, in one place."""

import os
from dataclasses import dataclass
from pathlib import Path

# Project root = two levels above this file (src/freeassist/config.py).
ROOT = Path(__file__).resolve().parents[2]

# Small multilingual E5 model (384 dims, ~470 MB, fast on CPU).
# E5 models expect a "query: " / "passage: " prefix on every input text.
DEFAULT_EMBED_MODEL = "intfloat/multilingual-e5-small"


@dataclass(frozen=True)
class Settings:
    kb_path: Path  # provided knowledge base (read-only source)
    trees_path: Path  # provided diagnostic trees
    overlay_path: Path  # our small fixes on top of the trees
    subscribers_path: Path  # fictional subscriber personas for the mock tools
    index_dir: Path  # generated search index (gitignored)
    model_cache_dir: Path  # downloaded embedding model files (gitignored)
    embed_model: str
    llm_base_url: str | None
    llm_api_key: str | None
    llm_model: str | None
    rerank_model: str | None  # optional cross-encoder, e.g. BAAI/bge-reranker-v2-m3-int8


def load_settings() -> Settings:
    """Read settings from environment variables, with project defaults."""
    env = os.environ.get
    return Settings(
        kb_path=Path(env("KB_PATH", ROOT / "prod_knowledge.sqlite3")),
        trees_path=Path(env("TREES_PATH", ROOT / "diagnoses.json")),
        overlay_path=Path(env("OVERLAY_PATH", ROOT / "trees_overlay.json")),
        subscribers_path=Path(env("SUBSCRIBERS_PATH", ROOT / "data" / "subscribers.json")),
        index_dir=Path(env("INDEX_DIR", ROOT / "index")),
        model_cache_dir=Path(env("MODEL_CACHE_DIR", ROOT / ".cache" / "fastembed")),
        embed_model=env("EMBED_MODEL", DEFAULT_EMBED_MODEL),
        llm_base_url=env("LLM_BASE_URL"),
        llm_api_key=env("LLM_API_KEY"),
        llm_model=env("LLM_MODEL"),
        rerank_model=env("RERANK_MODEL") or None,
    )
