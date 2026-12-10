"""Dense embeddings with fastembed (ONNX runtime: CPU-friendly, no PyTorch).

An embedding model turns a text into a fixed-size vector (here 384 numbers) so that texts
with similar meanings get similar vectors. Documents are embedded once, at index time;
each question is embedded at search time and compared with a dot product.

fastembed ships no small/base multilingual E5 model, so we register
`intfloat/multilingual-e5-small` from its official ONNX export on Hugging Face.
"""

import os
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # noisy on Windows

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType

_E5_SMALL = "intfloat/multilingual-e5-small"
_registered = False


def _register_e5_small() -> None:
    global _registered
    if _registered:
        return
    TextEmbedding.add_custom_model(
        model=_E5_SMALL,
        pooling=PoolingType.MEAN,  # E5 uses mean pooling
        normalization=True,  # unit vectors: dot product = cosine similarity
        sources=ModelSource(hf=_E5_SMALL),
        dim=384,
        model_file="onnx/model.onnx",
    )
    _registered = True


def _is_e5(model_name: str) -> bool:
    return "e5" in model_name.lower()


class Embedder:
    """Turns texts into normalised vectors. Handles the E5 "query:"/"passage:" prefixes."""

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        if model_name == _E5_SMALL:
            _register_e5_small()
        self.model_name = model_name
        self._model = TextEmbedding(model_name, cache_dir=str(cache_dir))
        self._prefix = _is_e5(model_name)

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if self._prefix:
            texts = [f"passage: {t}" for t in texts]
        # Texts in a batch are padded to the longest one. Sorting by length keeps
        # short texts together, which avoids most of the padding (about 5x faster on CPU).
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_vectors = list(self._model.embed([texts[i] for i in order], batch_size=batch_size))
        vectors = np.empty((len(texts), len(sorted_vectors[0])), dtype=np.float32)
        for vector, i in zip(sorted_vectors, order):
            vectors[i] = vector
        return vectors

    def embed_query(self, text: str) -> np.ndarray:
        if self._prefix:
            text = f"query: {text}"
        return np.array(next(iter(self._model.embed([text]))), dtype=np.float32)
