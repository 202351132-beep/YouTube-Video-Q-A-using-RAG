"""Split a timestamped transcript into overlapping chunks that keep their time range.

Chunks are built from whole transcript segments, so every chunk knows exactly
where it starts and ends in the video. That is what lets answers cite a moment.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: int
    start: float
    end: float
    text: str


def chunk_segments(segments: list[dict], target_words: int = 120, overlap_words: int = 30) -> list[Chunk]:
    """Greedily pack segments into chunks of about `target_words` words.

    Consecutive chunks share roughly `overlap_words` words so that an answer
    sitting on a chunk boundary is still retrievable in one piece.
    """
    if target_words <= 0:
        raise ValueError("target_words must be positive")
    if not 0 <= overlap_words < target_words:
        raise ValueError("overlap_words must be in [0, target_words)")

    chunks: list[Chunk] = []
    i, n = 0, len(segments)
    while i < n:
        words, j = 0, i
        while j < n and (words < target_words or j == i):
            words += len(segments[j]["text"].split())
            j += 1
        piece = segments[i:j]
        chunks.append(
            Chunk(
                id=len(chunks),
                start=piece[0]["start"],
                end=piece[-1]["end"],
                text=" ".join(s["text"] for s in piece),
            )
        )
        if j >= n:
            break
        # Step back far enough to keep ~overlap_words of shared context.
        back, k = 0, j
        while k - 1 > i and back < overlap_words:
            k -= 1
            back += len(segments[k]["text"].split())
        i = max(k, i + 1)
    return chunks
