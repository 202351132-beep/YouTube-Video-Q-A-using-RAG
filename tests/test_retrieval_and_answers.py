import json

import pytest
from fastapi.testclient import TestClient

from ytqa import VideoQA
from ytqa.answer import DONT_KNOW, LLMClient, _parse_llm_json, extractive_answer, llm_answer, validate
from ytqa.chunking import chunk_segments
from ytqa.retrieval import HybridRetriever


@pytest.fixture
def chunks(segments):
    return chunk_segments(segments, target_words=15, overlap_words=3)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_retrieval_finds_the_right_moment(chunks, embedder, mode):
    r = HybridRetriever(chunks, embedder, mode=mode)
    top = r.search("which energy sources would you bet on, fusion or solar?", k=2)
    assert any(h.chunk.start <= 120 < h.chunk.end for h in top)


def test_search_respects_k(chunks, embedder):
    assert len(HybridRetriever(chunks, embedder).search("games", k=3)) == 3


def test_extractive_skips_interviewer_questions(chunks, embedder):
    hits = HybridRetriever(chunks, embedder).search("favourite video game of all time", k=3)
    ans = extractive_answer("favourite video game of all time", hits, embedder)
    assert "Civilization" in ans.text
    assert "?" not in ans.text
    ids = {h.chunk.id for h in hits}
    assert ans.citations and all(c.chunk_id in ids for c in ans.citations)


def test_validate_drops_invented_citations(chunks, embedder):
    hits = HybridRetriever(chunks, embedder).search("energy", k=2)
    real = hits[0].chunk.id
    ans = validate({"answerable": True, "answer": "Fusion and solar.", "citations": [real, 999, "x"]}, hits)
    assert [c.chunk_id for c in ans.citations] == [real]
    assert "dropped 2" in ans.note


def test_validate_rejects_answers_without_valid_citations(chunks, embedder):
    hits = HybridRetriever(chunks, embedder).search("energy", k=2)
    with pytest.raises(ValueError):
        validate({"answerable": True, "answer": "Fusion.", "citations": [999]}, hits)


def test_validate_unanswerable(chunks, embedder):
    hits = HybridRetriever(chunks, embedder).search("energy", k=2)
    assert validate({"answerable": False}, hits).text == DONT_KNOW


def test_parse_llm_json_handles_code_fences():
    assert _parse_llm_json('```json\n{"answer": "x", "citations": [1]}\n```')["citations"] == [1]
    with pytest.raises(ValueError):
        _parse_llm_json("no json here")


class FakeLLM(LLMClient):
    name = "fake-llm"

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_llm_answer_uses_valid_reply(chunks, embedder):
    hits = HybridRetriever(chunks, embedder).search("energy sources", k=2)
    llm = FakeLLM(json.dumps({"answerable": True, "answer": "Fusion and solar.", "citations": [hits[0].chunk.id]}))
    ans = llm_answer("energy sources?", hits, llm, embedder)
    assert ans.backend == "fake-llm" and ans.text == "Fusion and solar."
    assert "Question: energy sources?" in llm.prompts[0]


@pytest.mark.parametrize("reply", ["not json", json.dumps({"answer": "x", "citations": [12345]}), RuntimeError("down")])
def test_llm_answer_falls_back_to_extractive(chunks, embedder, reply):
    hits = HybridRetriever(chunks, embedder).search("energy sources", k=2)
    ans = llm_answer("energy sources?", hits, FakeLLM(reply), embedder)
    assert ans.backend == "extractive" and "fallback" in ans.note
    assert all(c.chunk_id in {h.chunk.id for h in hits} for c in ans.citations)


def test_pipeline_answers_and_refuses(segments, embedder):
    qa = VideoQA(segments, video_id="-HzgcbRXUK8", embedder=embedder, chunk_words=15, overlap_words=3,
                 min_similarity=0.35)
    good = qa.ask("Which game is your favourite of all time?")
    assert good.answerable and "Civilization" in good.text
    out = qa.to_dict(good)
    assert out["citations"][0]["url"].startswith("https://www.youtube.com/watch?v=-HzgcbRXUK8&t=")

    bad = qa.ask("zebra quantum lasagna?")
    assert not bad.answerable and bad.text == DONT_KNOW


def test_web_endpoint(monkeypatch, segments, embedder):
    from ytqa import web

    qa = VideoQA(segments, video_id="-HzgcbRXUK8", embedder=embedder, chunk_words=15, overlap_words=3,
                 min_similarity=0.35)
    monkeypatch.setattr(web, "_get_qa", lambda vid: qa)
    client = TestClient(web.app)
    r = client.post("/ask", json={"video": "https://youtu.be/-HzgcbRXUK8", "question": "favourite game?"})
    assert r.status_code == 200 and "Civilization" in r.json()["text"]
    assert client.post("/ask", json={"video": "nope", "question": "hello?"}).status_code == 400
    assert client.get("/health").json()["status"] == "ok"
