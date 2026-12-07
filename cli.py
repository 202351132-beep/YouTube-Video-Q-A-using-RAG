"""Command line: ask questions about a YouTube video.

    ytqa "https://youtu.be/-HzgcbRXUK8" "When does Demis expect AGI?"
    ytqa -HzgcbRXUK8                         # interactive mode
    ytqa VIDEO "question" --backend ollama   # local LLM via Ollama
    ytqa VIDEO "question" --backend hf       # Hugging Face free tier (HF_TOKEN)
"""

from __future__ import annotations

import argparse
import json
import sys

from .pipeline import VideoQA
from .transcript import fmt_ts, youtube_link


def print_answer(qa: VideoQA, ans) -> None:
    print(f"\n{ans.text}\n")
    for c in ans.citations:
        link = f"  {youtube_link(qa.video_id, c.start)}" if qa.video_id else ""
        print(f"  [{fmt_ts(c.start)}–{fmt_ts(c.end)}]{link}")
    if ans.note:
        print(f"  ({ans.note})")
    print(f"  backend: {ans.backend}\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ytqa", description="Ask questions about a YouTube video.")
    ap.add_argument("video", help="YouTube URL or video ID (or a transcript .json with --file)")
    ap.add_argument("question", nargs="?", help="question; omit for interactive mode")
    ap.add_argument("--file", action="store_true", help="treat VIDEO as a local transcript JSON file")
    ap.add_argument("--backend", default="extractive",
                    help="extractive (default) | ollama[:model] | hf[:model] | groq[:model] | openai[:model]")
    ap.add_argument("--embedder", default="wordllama", help="wordllama (default) | sentence-transformers")
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "dense"])
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--json", action="store_true", help="print the answer as JSON")
    args = ap.parse_args(argv)

    kwargs = dict(backend=args.backend, embedder=args.embedder, mode=args.mode, top_k=args.top_k)
    qa = VideoQA.from_file(args.video, **kwargs) if args.file else VideoQA.from_youtube(args.video, **kwargs)

    def handle(q: str) -> None:
        ans = qa.ask(q)
        if args.json:
            print(json.dumps(qa.to_dict(ans), indent=2))
        else:
            print_answer(qa, ans)

    if args.question:
        handle(args.question)
        return 0

    print(f"Loaded {len(qa.chunks)} chunks. Ask a question (empty line to quit).")
    for line in sys.stdin:
        q = line.strip()
        if not q:
            break
        handle(q)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
