"""End-to-end pipeline: transcript -> chunks -> hybrid index -> answer with citations."""

from __future__ import annotations

from dataclasses import asdict

from . import transcript as tr
from .answer import DONT_KNOW, Answer, extractive_answer, llm_answer, make_client
from .chunking import chunk_segments
from .embeddings import Embedder, get_embedder
from .retrieval import HybridRetriever

# A question whose best-matching chunk is less similar than this gets
# "I couldn't find that". Chosen on the dev half of eval/questions_demis475.jsonl
# and reported on the held-out test half; see eval/results.md. Calibrated for
# the default "wordllama" embedder: re-run the eval if you switch embedders.
DEFAULT_MIN_SIMILARITY = 0.325


class VideoQA:
    def __init__(
        self,
        segments: list[dict],
        video_id: str | None = None,
        embedder: Embedder | str = "wordllama",
        backend: str = "extractive",
        mode: str = "hybrid",
        top_k: int = 4,
        chunk_words: int = 120,
        overlap_words: int = 30,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
    ):
        self.video_id = video_id
        self.embedder = get_embedder(embedder) if isinstance(embedder, str) else embedder
        self.chunks = chunk_segments(segments, chunk_words, overlap_words)
        self.retriever = HybridRetriever(self.chunks, self.embedder, mode=mode)
        self.client = make_client(backend)
        self.top_k = top_k
        self.min_similarity = min_similarity

    @classmethod
    def from_youtube(cls, video: str, **kwargs) -> "VideoQA":
        video_id = tr.parse_video_id(video)
        return cls(tr.fetch(video_id), video_id=video_id, **kwargs)

    @classmethod
    def from_file(cls, path: str, video_id: str | None = None, **kwargs) -> "VideoQA":
        return cls(tr.load_file(path), video_id=video_id, **kwargs)

    def ask(self, question: str) -> Answer:
        hits = self.retriever.search(question, self.top_k)
        best = max((h.dense for h in hits), default=0.0)
        if not hits or best < self.min_similarity:
            return Answer(DONT_KNOW, answerable=False, note=f"best similarity {best:.2f} < {self.min_similarity}")
        if self.client is None:
            return extractive_answer(question, hits, self.embedder)
        return llm_answer(question, hits, self.client, self.embedder)

    def to_dict(self, ans: Answer) -> dict:
        d = asdict(ans)
        for c in d["citations"]:
            c["timestamp"] = tr.fmt_ts(c["start"])
            if self.video_id:
                c["url"] = tr.youtube_link(self.video_id, c["start"])
        return d
