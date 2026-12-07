"""Local text embedders. No API key is needed for either backend.

- "wordllama" (default): a 16 MB static embedding model that runs instantly on CPU.
- "sentence-transformers": all-MiniLM-L6-v2 by default; slower, usually more accurate.
"""

from __future__ import annotations

import numpy as np


class Embedder:
    name = "base"

    def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class WordLlamaEmbedder(Embedder):
    name = "wordllama"

    def __init__(self, dim: int = 256):
        from wordllama import WordLlama

        self.model = WordLlama.load(dim=dim)

    def embed(self, texts: list[str]) -> np.ndarray:
        return _l2_normalize(self.model.embed(texts))


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.name = f"sentence-transformers:{model_name.split('/')[-1]}"

    def embed(self, texts: list[str]) -> np.ndarray:
        return _l2_normalize(self.model.encode(texts, batch_size=32, show_progress_bar=False))


def get_embedder(name: str = "wordllama") -> Embedder:
    if name == "wordllama":
        return WordLlamaEmbedder()
    if name in ("sentence-transformers", "st", "minilm"):
        return SentenceTransformerEmbedder()
    if name.startswith("sentence-transformers:"):
        return SentenceTransformerEmbedder(name.split(":", 1)[1])
    raise ValueError(f"Unknown embedder: {name}")
