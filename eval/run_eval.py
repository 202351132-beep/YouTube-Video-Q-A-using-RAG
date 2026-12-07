"""Evaluate retrieval and "I don't know" behaviour on a labelled question set.

Each answerable question has a gold time range [start, end] (seconds) where the
answer is said in the video. A retrieved chunk counts as a hit if its time range
overlaps the gold range. Unanswerable questions are about things never discussed.

Metrics
- hit@1 / hit@k: is a correct chunk ranked first / anywhere in the top k?
- MRR@10: mean reciprocal rank of the first correct chunk.
- Abstention: the system says "I couldn't find that" when the best chunk's
  cosine similarity is below a threshold. The threshold is chosen on the dev
  half of the questions and reported on the held-out test half, so the number
  is not tuned on the data it is reported on.

Usage
    python eval/run_eval.py                       # downloads the YouTube transcript
    python eval/run_eval.py --transcript t.json   # use a local transcript file
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ytqa import transcript as tr  # noqa: E402
from ytqa.chunking import chunk_segments  # noqa: E402
from ytqa.embeddings import get_embedder  # noqa: E402
from ytqa.retrieval import HybridRetriever  # noqa: E402

HERE = Path(__file__).parent
VIDEO_ID = "-HzgcbRXUK8"  # Lex Fridman Podcast #475, Demis Hassabis (2h 27m)


def overlaps(chunk, gold) -> bool:
    return chunk.start < gold[1] and chunk.end > gold[0]


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_config(segments, questions, embedder, mode, chunk_words, overlap, k=4):
    chunks = chunk_segments(segments, chunk_words, overlap)
    t0 = time.perf_counter()
    retriever = HybridRetriever(chunks, embedder, mode=mode)
    build_s = time.perf_counter() - t0

    rows, q_times = [], []
    for q in questions:
        t1 = time.perf_counter()
        hits = retriever.search(q["question"], k=10)
        q_times.append(time.perf_counter() - t1)
        best_sim = max(h.dense for h in hits[:k])
        rank = None
        if q["answerable"]:
            for i, h in enumerate(hits):
                if overlaps(h.chunk, q["gold"]):
                    rank = i + 1
                    break
        rows.append({**q, "rank": rank, "best_sim": best_sim})

    ans = [r for r in rows if r["answerable"]]
    metrics = {
        "mode": mode,
        "chunk_words": chunk_words,
        "chunks": len(chunks),
        "hit@1": np.mean([r["rank"] == 1 for r in ans]),
        f"hit@{k}": np.mean([r["rank"] is not None and r["rank"] <= k for r in ans]),
        "mrr@10": np.mean([1 / r["rank"] if r["rank"] else 0 for r in ans]),
        "index_build_s": build_s,
        "query_ms": 1000 * float(np.median(q_times)),
    }
    return metrics, rows


def choose_threshold(rows) -> float:
    """Pick the similarity cutoff that maximises balanced accuracy on dev rows."""
    dev = [r for r in rows if r["split"] == "dev"]
    best_t, best_score = 0.0, -1.0
    for t in np.arange(0.05, 0.60, 0.005):
        score = balanced_accuracy(dev, t)
        if score > best_score + 1e-9:
            best_t, best_score = float(t), score
    return round(best_t, 3)


def balanced_accuracy(rows, t) -> float:
    pos = [r for r in rows if r["answerable"]]
    neg = [r for r in rows if not r["answerable"]]
    tpr = np.mean([r["best_sim"] >= t for r in pos]) if pos else 0
    tnr = np.mean([r["best_sim"] < t for r in neg]) if neg else 0
    return (tpr + tnr) / 2


def abstention_report(rows, t, k=4) -> dict:
    test = [r for r in rows if r["split"] == "test"]
    pos = [r for r in test if r["answerable"]]
    neg = [r for r in test if not r["answerable"]]
    answered_right = [r for r in pos if r["best_sim"] >= t and r["rank"] and r["rank"] <= k]
    return {
        "threshold": t,
        "test_answerable": len(pos),
        "test_unanswerable": len(neg),
        "answered_with_correct_chunk": len(answered_right),
        "wrongly_refused": sum(r["best_sim"] < t for r in pos),
        "correctly_refused": sum(r["best_sim"] < t for r in neg),
        "balanced_accuracy": balanced_accuracy(test, t),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcript", help="local transcript JSON; default downloads from YouTube")
    ap.add_argument("--questions", default=str(HERE / "questions_demis475.jsonl"))
    ap.add_argument("--embedder", default="wordllama")
    ap.add_argument("--out", default=str(HERE / "results.md"))
    args = ap.parse_args()

    segments = tr.load_file(args.transcript) if args.transcript else tr.fetch(VIDEO_ID)
    questions = load_questions(Path(args.questions))
    embedder = get_embedder(args.embedder)

    table, all_rows = [], {}
    for mode, cw in itertools.product(["bm25", "dense", "hybrid"], [60, 120, 240]):
        m, rows = evaluate_config(segments, questions, embedder, mode, cw, cw // 4)
        table.append(m)
        all_rows[(mode, cw)] = rows
        print(f"{mode:6s} chunk={cw:3d}  hit@1={m['hit@1']:.2f}  hit@4={m['hit@4']:.2f}  mrr={m['mrr@10']:.2f}")

    default = all_rows[("hybrid", 120)]
    t = choose_threshold(default)
    abst = abstention_report(default, t)
    misses = [r for r in default if r["answerable"] and not (r["rank"] and r["rank"] <= 4)]

    n_ans = sum(q["answerable"] for q in questions)
    lines = [
        "# Evaluation results",
        "",
        f"Video: Lex Fridman Podcast #475 with Demis Hassabis (`{VIDEO_ID}`), {len(segments)} transcript segments, "
        f"~{sum(len(s['text'].split()) for s in segments):,} words.",
        f"Questions: {n_ans} answerable (each labelled with the time range where the answer is said) and "
        f"{len(questions) - n_ans} about things never discussed. Embedder: `{embedder.name}`. Top-k = 4.",
        "",
        "## Retrieval: is the right part of the video retrieved?",
        "",
        "| Retriever | Chunk size (words) | Chunks | hit@1 | hit@4 | MRR@10 | Median query |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in table:
        lines.append(
            f"| {m['mode']} | {m['chunk_words']} | {m['chunks']} | {m['hit@1']:.2f} | {m['hit@4']:.2f} | "
            f"{m['mrr@10']:.2f} | {m['query_ms']:.1f} ms |"
        )
    lines += [
        "",
        "## Saying \"I couldn't find that\" (hybrid, 120-word chunks)",
        "",
        f"Threshold on best-chunk cosine similarity chosen on the dev half: **{abst['threshold']}**. "
        "Reported on the held-out test half:",
        "",
        f"- Answerable questions answered from a correct chunk: {abst['answered_with_correct_chunk']}/{abst['test_answerable']}",
        f"- Answerable questions wrongly refused: {abst['wrongly_refused']}/{abst['test_answerable']}",
        f"- Unanswerable questions correctly refused: {abst['correctly_refused']}/{abst['test_unanswerable']}",
        f"- Balanced accuracy of the answer/refuse decision: {abst['balanced_accuracy']:.2f}",
        "",
        "## Misses (hybrid, 120-word chunks, correct chunk not in top 4)",
        "",
    ]
    lines += [f"- {r['question']} (gold {tr.fmt_ts(r['gold'][0])}–{tr.fmt_ts(r['gold'][1])})" for r in misses] or ["- none"]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nthreshold={t}  {abst}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
