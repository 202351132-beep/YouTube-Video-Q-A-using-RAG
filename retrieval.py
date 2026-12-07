"""Hybrid retrieval: BM25 keyword search + dense vector search, fused with RRF.

Why both: BM25 nails exact names and rare terms ("AlphaEvolve", "Navier-Stokes"),
while dense embeddings catch paraphrases ("how soon is AGI?" vs "50% chance by
2030"). Reciprocal Rank Fusion combines the two rankings without having to
calibrate their very different score scales.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be but by can could did do does for from had has have he her his how i if in into is it its "
    "just like me my of on or our she so than that the their them then there these they this to too us was we were "
    "what when where which who why will with would you your about any some been being very really kind sort yeah "
    "think know".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused score used for ranking
    dense: float  # cosine similarity to the question (for the "don't know" check)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, mode: str = "hybrid", rrf_k: int = 60):
        if mode not in ("hybrid", "bm25", "dense"):
            raise ValueError("mode must be hybrid, bm25 or dense")
        self.chunks = chunks
        self.embedder = embedder
        self.mode = mode
        self.rrf_k = rrf_k

        from rank_bm25 import BM25Okapi

        self.bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks])
        self.vectors = embedder.embed([c.text for c in chunks])

        import faiss

        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)

    def _dense_rank(self, qvec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sims, idx = self.index.search(qvec[None, :], len(self.chunks))
        return idx[0], sims[0]

    def search(self, question: str, k: int = 4) -> list[Hit]:
        qvec = self.embedder.embed([question])[0]
        dense_order, dense_sims = self._dense_rank(qvec)
        dense_sim_by_id = dict(zip(dense_order.tolist(), dense_sims.tolist()))

        if self.mode == "dense":
            order = dense_order.tolist()
            scores = {cid: dense_sim_by_id[cid] for cid in order}
        else:
            bm = self.bm25.get_scores(tokenize(question) or ["_"])
            bm_order = np.argsort(-bm).tolist()
            if self.mode == "bm25":
                order, scores = bm_order, {cid: float(bm[cid]) for cid in bm_order}
            else:
                scores: dict[int, float] = {}
                for ranking in (bm_order, dense_order.tolist()):
                    for rank, cid in enumerate(ranking):
                        scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                order = sorted(scores, key=scores.get, reverse=True)

        return [Hit(self.chunks[cid], float(scores[cid]), float(dense_sim_by_id[cid])) for cid in order[:k]]
