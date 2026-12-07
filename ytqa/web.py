"""Small web app: paste a YouTube link, ask questions, click timestamps.

    uvicorn ytqa.web:app --reload        # then open http://localhost:8000
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .pipeline import VideoQA
from .transcript import parse_video_id

app = FastAPI(title="YouTube Video Q&A", version="2.0.0")
STATIC = Path(__file__).resolve().parent.parent / "web" / "index.html"
BACKEND = os.getenv("YTQA_BACKEND", "extractive")


class AskRequest(BaseModel):
    video: str = Field(..., description="YouTube URL or 11-character video ID")
    question: str = Field(..., min_length=3, max_length=500)


@lru_cache(maxsize=8)
def _get_qa(video_id: str) -> VideoQA:
    return VideoQA.from_youtube(video_id, backend=BACKEND)


@app.get("/")
def index():
    return FileResponse(STATIC)


@app.get("/health")
def health():
    return {"status": "ok", "backend": BACKEND}


@app.post("/ask")
def ask(req: AskRequest):
    try:
        video_id = parse_video_id(req.video)
    except ValueError as e:
        raise HTTPException(400, str(e))
    try:
        qa = _get_qa(video_id)
    except Exception as e:  # no captions, private video, network error...
        raise HTTPException(422, f"Could not load a transcript for {video_id}: {e}")
    return {"video_id": video_id, **qa.to_dict(qa.ask(req.question))}
