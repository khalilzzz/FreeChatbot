"""Shared test helpers: fake embedder and fake LLM, so tests need no model and no API key."""

import re
import zlib
from collections.abc import Iterator

import numpy as np
import pytest

from freeassist.config import load_settings
from freeassist.kb.build import build_index


class FakeEmbedder:
    """Bag-of-words hashed into 64 dims: deterministic, good enough to test the plumbing."""

    model_name = "fake"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(64, dtype=np.float32)
        for w in re.findall(r"\w+", text.lower()):
            v[zlib.crc32(w.encode()) % 64] += 1
        return v / (np.linalg.norm(v) or 1)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class FakeLLM:
    """Returns scripted decisions in order, and records every call."""

    def __init__(self, decisions=(), answer: str = "- Réponse de test [art.1]"):
        self.decisions = list(decisions)
        self.answer = answer
        self.structured_calls: list[str] = []  # user prompts received

    def structured(self, system: str, user: str, output):
        self.structured_calls.append(user)
        decision = self.decisions.pop(0)
        if isinstance(decision, Exception):
            raise decision
        return output.model_validate(decision)

    def stream(self, system: str, user: str) -> Iterator[str]:
        yield from self.answer.split(" ")


@pytest.fixture(scope="session")
def fake_index_dir(tmp_path_factory):
    index_dir = tmp_path_factory.mktemp("index")
    build_index(load_settings().kb_path, index_dir, FakeEmbedder())
    return index_dir
