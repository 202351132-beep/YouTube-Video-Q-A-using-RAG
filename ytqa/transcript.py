"""Load a YouTube transcript as a list of timestamped segments.

A segment is a dict: {"start": float seconds, "end": float seconds, "text": str}.
Transcripts are cached to disk so a video is only downloaded once.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

Segment = dict

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_URL_PATTERNS = [
    re.compile(r"(?:v=|/v/|/embed/|/shorts/|/live/)([A-Za-z0-9_-]{11})"),
    re.compile(r"youtu\.be/([A-Za-z0-9_-]{11})"),
]

DEFAULT_CACHE = Path.home() / ".cache" / "ytqa" / "transcripts"


def parse_video_id(url_or_id: str) -> str:
    """Accept a bare 11-character video ID or any common YouTube URL form."""
    s = url_or_id.strip()
    if _ID_RE.match(s):
        return s
    for pat in _URL_PATTERNS:
        m = pat.search(s)
        if m:
            return m.group(1)
    raise ValueError(f"Could not find a YouTube video ID in: {url_or_id!r}")


def normalize(raw: Iterable[dict]) -> list[Segment]:
    """Turn raw snippets (start, optional duration/end, text) into clean segments.

    Missing end times are filled from the next segment's start.
    """
    rows = []
    for r in raw:
        text = " ".join(str(r.get("text", "")).split())
        if not text:
            continue
        start = float(r["start"])
        end = r.get("end")
        if end is None and r.get("duration") is not None:
            end = start + float(r["duration"])
        rows.append({"start": start, "end": None if end is None else float(end), "text": text})
    rows.sort(key=lambda x: x["start"])
    for i, r in enumerate(rows):
        if r["end"] is None:
            r["end"] = rows[i + 1]["start"] if i + 1 < len(rows) else r["start"] + 10.0
    return rows


def load_file(path: str | Path) -> list[Segment]:
    """Load segments from a JSON file (a list of {start, end|duration, text})."""
    with open(path, encoding="utf-8") as f:
        return normalize(json.load(f))


def fetch(video: str, languages: tuple[str, ...] = ("en",), cache_dir: Path | None = DEFAULT_CACHE) -> list[Segment]:
    """Download a video's transcript (or read it from cache)."""
    video_id = parse_video_id(video)
    cache_path = None
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"{video_id}.json"
        if cache_path.exists():
            return load_file(cache_path)

    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError as e:  # pragma: no cover - dependency is in requirements
        raise RuntimeError("Install youtube-transcript-api to download transcripts") from e

    fetched = YouTubeTranscriptApi().fetch(video_id, languages=list(languages))
    raw = [{"start": s.start, "duration": s.duration, "text": s.text} for s in fetched]
    segments = normalize(raw)
    if not segments:
        raise RuntimeError(f"Transcript for {video_id} is empty")

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(segments), encoding="utf-8")
    return segments


def fmt_ts(seconds: float) -> str:
    """Format seconds as H:MM:SS or M:SS."""
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def youtube_link(video_id: str, seconds: float) -> str:
    return f"https://www.youtube.com/watch?v={video_id}&t={int(seconds)}s"
