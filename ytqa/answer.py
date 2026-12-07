"""Turn retrieved chunks into an answer with timestamped citations.

Backends:
- "extractive" (default, no model, no key): picks the transcript sentences that
  best answer the question and returns them verbatim with timestamps.
- "ollama": a local LLM through Ollama (e.g. llama3.2, qwen2.5). Free, offline.
- "openai-compatible": any OpenAI-style chat API: Hugging Face Inference
  Providers (free tier, HF_TOKEN), Groq, OpenAI, LM Studio, vLLM.

LLM output is forced into JSON and checked: an answer may only cite context
blocks it was actually given. Anything malformed falls back to extractive mode,
so the system never returns an unsupported citation.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

from .embeddings import Embedder
from .retrieval import Hit, tokenize

DONT_KNOW = "I couldn't find that in this video."

PROMPT = """You answer questions about a YouTube video using ONLY the transcript excerpts below.
Each excerpt has an id in square brackets and a timestamp.

Rules:
- Use only facts stated in the excerpts. Do not use outside knowledge.
- If the excerpts do not contain the answer, set "answerable" to false.
- Cite the ids of the excerpts you used.
- Reply with JSON only, in this exact shape:
  {{"answerable": true, "answer": "<2-4 sentences>", "citations": [<ids>]}}

Excerpts:
{context}

Question: {question}
JSON:"""


@dataclass
class Citation:
    chunk_id: int
    start: float
    end: float


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    answerable: bool = True
    backend: str = "extractive"
    note: str = ""


def build_context(hits: list[Hit]) -> str:
    from .transcript import fmt_ts

    return "\n\n".join(f"[{h.chunk.id}] ({fmt_ts(h.chunk.start)}) {h.chunk.text}" for h in hits)


# ---------------------------------------------------------------- extractive

_SENT = re.compile(r"(?<=[.!?])\s+")


def extractive_answer(question: str, hits: list[Hit], embedder: Embedder, max_passages: int = 2) -> Answer:
    """Return the transcript passages that best answer the question, verbatim.

    Candidates are windows of two consecutive statements (questions asked by the
    interviewer are skipped, since they restate the topic rather than answer it).
    A passage is scored by embedding similarity plus keyword overlap with the
    question; ties go to the higher-ranked retrieved chunk.
    """
    candidates, seen_text = [], set()  # (chunk, passage, retrieval_rank)
    for rank, h in enumerate(hits):
        sents = [s.strip() for s in _SENT.split(h.chunk.text) if len(s.split()) >= 5 and not s.strip().endswith("?")]
        for i in range(len(sents)):
            passage = " ".join(sents[i : i + 2])
            if passage not in seen_text:
                seen_text.add(passage)
                candidates.append((h.chunk, passage, rank))
    if not candidates:
        return Answer(DONT_KNOW, answerable=False)

    qvec = embedder.embed([question])[0]
    dense = embedder.embed([p for _, p, _ in candidates]) @ qvec
    qtok = set(tokenize(question))
    overlap = np.array([len(qtok & set(tokenize(p))) / (len(qtok) or 1) for _, p, _ in candidates])
    rank_bonus = np.array([0.05 * (len(hits) - r) / len(hits) for _, _, r in candidates])
    score = dense + 0.5 * overlap + rank_bonus

    chosen, used_sents = [], set()
    order = np.argsort(-score)
    best = score[order[0]]
    for i in order:
        if chosen and score[i] < 0.85 * best:
            break  # only add a second passage if it is nearly as relevant as the first
        chunk, passage, _ = candidates[i]
        parts = set(_SENT.split(passage))
        if parts & used_sents:
            continue  # skip passages that repeat a sentence we already chose
        chosen.append((chunk, passage))
        used_sents |= parts
        if len(chosen) == max_passages:
            break

    chosen.sort(key=lambda x: x[0].start)  # read in video order
    cites, seen = [], set()
    for chunk, _ in chosen:
        if chunk.id not in seen:
            seen.add(chunk.id)
            cites.append(Citation(chunk.id, chunk.start, chunk.end))
    return Answer(" … ".join(p for _, p in chosen), cites, True, "extractive")


# ---------------------------------------------------------------- LLM backends


def _parse_llm_json(raw: str) -> dict:
    """Pull the first JSON object out of a model reply."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in reply")
    return json.loads(raw[start : end + 1])


def validate(data: dict, hits: list[Hit]) -> Answer:
    """Keep only citations that point at chunks we actually supplied."""
    by_id = {h.chunk.id: h.chunk for h in hits}
    if not data.get("answerable", True):
        return Answer(DONT_KNOW, answerable=False)
    text = str(data.get("answer", "")).strip()
    raw_cites = data.get("citations", []) or []
    cites, dropped = [], 0
    for c in raw_cites:
        try:
            cid = int(c)
        except (TypeError, ValueError):
            dropped += 1
            continue
        if cid in by_id:
            ch = by_id[cid]
            cites.append(Citation(cid, ch.start, ch.end))
        else:
            dropped += 1
    if not text or not cites:
        raise ValueError("answer had no valid citations")
    return Answer(text, cites, True, note=f"dropped {dropped} invalid citation(s)" if dropped else "")


class LLMClient:
    name = "llm"

    def complete(self, prompt: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError


class OllamaClient(LLMClient):
    def __init__(self, model: str = "llama3.2", host: str | None = None, timeout: float = 120):
        self.model = model
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{model}"

    def complete(self, prompt: str) -> str:
        import httpx

        r = httpx.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]


class OpenAICompatibleClient(LLMClient):
    """Works with Hugging Face Inference Providers, Groq, OpenAI, LM Studio, vLLM."""

    PRESETS = {
        "hf": ("https://router.huggingface.co/v1", "HF_TOKEN", "meta-llama/Llama-3.1-8B-Instruct"),
        "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.1-8b-instant"),
        "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o-mini"),
    }

    def __init__(self, preset: str = "hf", model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, timeout: float = 60):
        default_url, key_env, default_model = self.PRESETS.get(preset, (None, None, None))
        self.base_url = (base_url or default_url or "").rstrip("/")
        self.api_key = api_key or (os.getenv(key_env) if key_env else None)
        self.model = model or default_model
        self.timeout = timeout
        if not self.base_url or not self.model:
            raise ValueError("base_url and model are required for a custom endpoint")
        self.name = f"{preset}:{self.model}"

    def complete(self, prompt: str) -> str:
        import httpx

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = httpx.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json={"model": self.model, "temperature": 0.1,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def llm_answer(question: str, hits: list[Hit], client: LLMClient, embedder: Embedder) -> Answer:
    """Ask the LLM; fall back to extractive if the reply is unusable."""
    prompt = PROMPT.format(context=build_context(hits), question=question)
    try:
        ans = validate(_parse_llm_json(client.complete(prompt)), hits)
        ans.backend = client.name
        return ans
    except Exception as e:  # network error, bad JSON, invented citations...
        ans = extractive_answer(question, hits, embedder)
        ans.note = f"LLM reply unusable ({type(e).__name__}: {e}); used extractive fallback"
        return ans


def make_client(backend: str, model: str | None = None) -> LLMClient | None:
    """'extractive' -> None; 'ollama[:model]'; 'hf'|'groq'|'openai'[:model]."""
    name, _, inline_model = backend.partition(":")
    model = model or inline_model or None
    if name == "extractive":
        return None
    if name == "ollama":
        return OllamaClient(model or "llama3.2")
    if name in OpenAICompatibleClient.PRESETS:
        return OpenAICompatibleClient(name, model)
    raise ValueError(f"Unknown backend: {backend}")
