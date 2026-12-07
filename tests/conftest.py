import hashlib
import re

import numpy as np
import pytest

from ytqa.embeddings import Embedder


class FakeEmbedder(Embedder):
    """Deterministic bag-of-words hashing embedder: no model download needed."""

    name = "fake"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def segments():
    lines = [
        "Welcome to the show, today we talk about science and games.",
        "What is your favourite video game of all time?",
        "My favourite game of all time is Civilization, I loved Civilization two.",
        "Let us talk about energy for a moment.",
        "I think fusion and solar are the two energy sources I would bet on.",
        "Fusion needs us to control the plasma inside the reactor quickly.",
        "Now some questions about biology and cells.",
        "I would start by simulating a yeast cell because it is well understood.",
        "Thanks for listening to this conversation.",
    ]
    return [{"start": i * 30.0, "end": (i + 1) * 30.0, "text": t} for i, t in enumerate(lines)]
