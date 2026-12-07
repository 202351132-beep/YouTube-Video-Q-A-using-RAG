import pytest

from ytqa.chunking import chunk_segments
from ytqa.transcript import fmt_ts, normalize, parse_video_id, youtube_link


@pytest.mark.parametrize(
    "value",
    [
        "-HzgcbRXUK8",
        "https://www.youtube.com/watch?v=-HzgcbRXUK8",
        "https://www.youtube.com/watch?v=-HzgcbRXUK8&t=120s",
        "https://youtu.be/-HzgcbRXUK8",
        "https://www.youtube.com/shorts/-HzgcbRXUK8",
        "https://www.youtube.com/embed/-HzgcbRXUK8",
    ],
)
def test_parse_video_id(value):
    assert parse_video_id(value) == "-HzgcbRXUK8"


def test_parse_video_id_rejects_garbage():
    with pytest.raises(ValueError):
        parse_video_id("not a youtube link")


def test_normalize_fills_end_and_drops_empty():
    segs = normalize([{"start": 5, "text": "b"}, {"start": 0, "duration": 2, "text": "a"}, {"start": 9, "text": "  "}])
    assert [s["text"] for s in segs] == ["a", "b"]
    assert segs[0]["end"] == 2.0
    assert segs[1]["end"] == 15.0  # last segment gets a default length


def test_timestamps_and_links():
    assert fmt_ts(75) == "1:15"
    assert fmt_ts(3725) == "1:02:05"
    assert youtube_link("abc", 90.7) == "https://www.youtube.com/watch?v=abc&t=90s"


def test_chunks_cover_everything_in_order(segments):
    chunks = chunk_segments(segments, target_words=20, overlap_words=5)
    joined = " ".join(c.text for c in chunks)
    for s in segments:
        assert s["text"] in joined
    starts = [c.start for c in chunks]
    assert starts == sorted(starts)
    assert all(c.end > c.start for c in chunks)
    assert chunks[0].start == 0 and chunks[-1].end == segments[-1]["end"]


def test_chunks_overlap(segments):
    chunks = chunk_segments(segments, target_words=20, overlap_words=8)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start < a.end  # consecutive chunks share at least one segment


def test_single_long_segment_is_one_chunk():
    chunks = chunk_segments([{"start": 0, "end": 60, "text": "word " * 500}], target_words=50, overlap_words=10)
    assert len(chunks) == 1


@pytest.mark.parametrize("target,overlap", [(0, 0), (10, 10), (10, -1)])
def test_bad_chunk_settings(target, overlap):
    with pytest.raises(ValueError):
        chunk_segments([{"start": 0, "end": 1, "text": "x"}], target, overlap)
