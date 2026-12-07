# YouTube Video Q&A with RAG

Ask a question about any YouTube video and get an answer taken only from what is said in it, with a clickable link to the exact moment. If the video never covers it, the system says so instead of guessing.

**Runs fully on your machine. No API key needed.** An LLM is optional.

```text
$ ytqa "https://youtu.be/-HzgcbRXUK8" "Which game is his all-time favourite?"

Well, my favorite one of all time is Civilization, I have to say. That was the Civilization I and
Civilization II, my favorite games of all time.

  [28:25–29:03]  https://www.youtube.com/watch?v=-HzgcbRXUK8&t=1705s
  backend: extractive

$ ytqa "https://youtu.be/-HzgcbRXUK8" "What did he say about Bitcoin?"

I couldn't find that in this video.
```

Example video: Lex Fridman Podcast #475 with Demis Hassabis (2 h 27 min, ~25,000 words, 239 chunks).

## Results

Evaluated on 48 hand-labelled questions about that episode: 36 whose answer location in the video is known, and 12 about things never discussed (Bitcoin, his favourite movie, cricket...). Questions are worded differently from the transcript, so retrieval can't just match exact phrases. Full results and method: [`eval/results.md`](eval/results.md).

**Retrieval (is the right moment of the video in the top 4?)**

| Retriever | hit@1 | hit@4 | MRR@10 |
|---|---|---|---|
| BM25 keywords only | 0.83 | 0.94 | 0.88 |
| Dense embeddings only | 0.83 | 0.89 | 0.87 |
| **Hybrid (BM25 + dense, RRF)** | **0.83** | **0.97** | **0.89** |

All with 120-word chunks. Median retrieval time is about 0.3 ms per question, including embedding it.

**Knowing when to say "I don't know".** The refuse threshold was picked on half the questions and tested on the other half:

- 17/18 answerable test questions answered from the correct part of the video
- 5/6 unanswerable test questions correctly refused; 1/18 answerable questions wrongly refused

The test set is small: one question moves a score by about 0.03 (retrieval) or about 0.17 (refusals). Treat the numbers as a sanity check, not a benchmark.

## How it works

```text
YouTube URL ─► 1. Transcript   youtube-transcript-api, cached to disk
              2. Chunk        ~120-word chunks of whole caption segments, 30-word overlap,
                              each chunk keeps its start/end time in the video
              3. Index        BM25 (keywords) + FAISS over WordLlama embeddings (meaning)
              4. Retrieve     top 4 chunks, rankings fused with Reciprocal Rank Fusion
              5. Gate         best chunk too dissimilar to the question? → "I couldn't find that"
              6. Answer       extractive (default) or an LLM, always with timestamp citations
              7. Validate     LLM may only cite chunks it was given, else fall back to extractive
```

## Design choices (and what I rejected)

**Hybrid retrieval instead of embeddings alone.** Dense-only retrieval missed 4 of 36 questions in the top 4; hybrid missed 1. BM25 catches exact names ("AlphaEvolve", "Navier-Stokes", "LMArena") that a small embedding model blurs, and embeddings catch paraphrases ("how soon is AGI?" vs "50% chance by 2030"). I fused them with Reciprocal Rank Fusion rather than a weighted sum, because BM25 and cosine scores live on different scales and RRF needs no tuning.

**Time-aligned chunks of about 120 words instead of fixed character splits.** Version 1 split a flattened transcript into 1,000-character chunks and lost all timing. Building chunks from whole caption segments keeps each chunk's start and end time, which is what makes clickable citations possible. In the eval, 60-word chunks were clearly worse (hybrid hit@4 0.92). 240-word chunks matched 120 on hit@4 (0.97) but were slightly worse at hit@1 and MRR, and they make citations less precise.

**Local models by default instead of a paid API.** Version 1 needed an OpenAI key. Now the default path is a 16 MB static embedding model (WordLlama) plus an extractive answerer that returns the best transcript passages verbatim. It costs nothing, runs offline after the first run (once the transcript and the embedder's tokenizer are cached), and it can't invent facts, because every word is a quote, though it can quote a less relevant passage. The trade-off is that answers are quotes, not summaries. For fluent answers, plug in a local LLM through Ollama, or a free hosted one.

**A similarity gate plus citation validation instead of trusting the prompt.** "Answer only from the context" in a prompt is not a guarantee. The pipeline refuses before generation when nothing relevant was retrieved. It also checks every citation an LLM returns against the chunks it was actually given. A reply with no valid citation, malformed JSON or a network error falls back to the extractive answer.

## Quick start

```bash
git clone https://github.com/202351132-beep/YouTube-Video-Q-A-using-RAG
cd YouTube-Video-Q-A-using-RAG
pip install -e .

ytqa "https://www.youtube.com/watch?v=-HzgcbRXUK8" "Which sources of energy would he bet on?"
ytqa -HzgcbRXUK8              # interactive: ask several questions about one video
```

Web app (paste a link, ask, click timestamps):

```bash
uvicorn ytqa.web:app --reload        # open http://localhost:8000
# or
docker build -t ytqa . && docker run -p 8000:8000 ytqa
```

Python:

```python
from ytqa import VideoQA

qa = VideoQA.from_youtube("https://youtu.be/-HzgcbRXUK8")
ans = qa.ask("Which organism would he start with to simulate a whole cell?")
print(ans.text, [c.start for c in ans.citations])
```

## Optional: LLM-written answers

| Backend | Cost | Setup |
|---|---|---|
| `extractive` (default) | free, offline | nothing |
| `ollama[:model]` | free, offline | install [Ollama](https://ollama.com), `ollama pull llama3.2` |
| `hf[:model]` | free tier | `export HF_TOKEN=...` (Hugging Face Inference Providers) |
| `groq[:model]` | free tier | `export GROQ_API_KEY=...` |
| `openai[:model]` | paid | `export OPENAI_API_KEY=...` |

```bash
ytqa VIDEO "question" --backend ollama
YTQA_BACKEND=ollama uvicorn ytqa.web:app      # web app with a local LLM
```

The LLM gets the top 4 chunks with ids and timestamps, and must reply in JSON (`answerable`, `answer`, `citations`). Better embeddings are one flag away: `pip install -e ".[st]"`, then `--embedder sentence-transformers`. Re-run the eval if you switch, because the refuse threshold is calibrated per embedder.

## Evaluate it yourself

```bash
python eval/run_eval.py                          # downloads the transcript, writes eval/results.md
python eval/run_eval.py --embedder sentence-transformers
```

The question set is in [`eval/questions_demis475.jsonl`](eval/questions_demis475.jsonl). Each answerable question has the time range where the answer is said, so a retrieved chunk counts as correct if it overlaps that range.

## Tests

```bash
pip install pytest && pytest -q        # 30 tests, offline, about 1 s
```

They use a fake embedder and a fake LLM, so they need no network or models. They cover URL parsing, chunk timing and overlap, all three retrieval modes, refusing unanswerable questions, dropping invented citations, falling back on bad LLM output, and the web API. GitHub Actions runs them on every push.

## Project structure

```text
ytqa/
  transcript.py   fetch + cache YouTube transcripts, parse any YouTube URL
  chunking.py     time-aligned overlapping chunks
  embeddings.py   WordLlama (default) or sentence-transformers
  retrieval.py    BM25 + FAISS hybrid with Reciprocal Rank Fusion
  answer.py       extractive answers, LLM backends, JSON + citation validation
  pipeline.py     VideoQA: the whole pipeline in one class
  cli.py          `ytqa` command
  web.py          FastAPI app (web/index.html is the UI)
eval/             labelled questions, eval script, results
tests/            offline pytest suite
notebooks/        version 1: the original LangChain + OpenAI notebook
```

## Limitations

- Needs captions: videos without captions (manual or auto-generated) can't be loaded yet. Whisper transcription is the obvious next step.
- Extractive answers are quotes, so they can include filler ("I mean, look…") and can't combine facts from distant parts of the video. Use an LLM backend for that.
- One labelled video, 48 questions. Enough to compare design choices on, not to claim general accuracy.
- English captions by default (`fetch(..., languages=("hi", "en"))` changes that).

## History

- **v1** (`notebooks/01_original_prototype_openai.ipynb`): LangChain + OpenAI embeddings + GPT-4o-mini, 1,000-character chunks, checked by hand on a few questions.
- **v2** (this version): runs locally with no API key, time-aligned chunks with timestamp citations, hybrid retrieval, refusal gate, citation validation, CLI, web app, Docker, tests, and a labelled evaluation.
