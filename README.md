# 📚 RAG Document Chatbot

> Ask questions about technical documents (PDF/TXT/MD) and get grounded answers **with page-level citations**, in Indonesian or English.

<!-- TODO: replace with a GIF of the demo (record with ScreenToGif / Kap) -->
![demo](docs/demo.gif)

**Live demo:** _TODO: link (Hugging Face Spaces / Cloud Run)_

## Why this project

<!-- TODO: rewrite this in your own words -->
Research papers are long, and many papers repeat or reinterpret each other's results. General-purpose LLMs answer confidently from memory and often mix up which paper said what. This chatbot answers **only** from a collection of 20+ RAG research papers, cites the exact file and page, and says "not found" instead of guessing.

## Architecture

```mermaid
flowchart LR
    A[PDF / TXT / MD] --> B[Parse, clean,<br/>drop reference lists]
    B --> C[Recursive chunking<br/>900 chars, 150 overlap<br/>+ paper title header]
    C --> D[Embeddings<br/>multilingual-e5-small]
    D --> E[(Qdrant<br/>vector DB)]
    C --> K[(BM25 index<br/>in memory)]
    Q[User question] --> F[Query embedding]
    Q --> S[Strip citations<br/>'Lewis et al. 2020']
    F --> E
    S --> K
    E -->|dense top-20| M[RRF fusion<br/>optional]
    K -->|keyword top-20| M
    M --> R[Cross-encoder re-ranker<br/>optional]
    R -->|top-5| G[Prompt builder<br/>context + titles + history]
    G --> H[Gemini LLM]
    H --> I[Answer + citations]
    I --> UI[Streamlit chat UI]
```

**Key design decisions**
- **No LangChain**: chunking, retrieval and prompting are written by hand to keep the logic transparent and easy to test.
- **Multilingual embeddings** (`multilingual-e5-small`): run locally for free and support Indonesian and English queries over the same documents.
- **Guardrail**: if no chunk passes `MIN_SCORE`, the LLM is not called and the bot answers "not found". This reduces hallucination.
- **Reference-list filter**: chunks that are mostly bibliography (citation patterns per 100 words) are dropped at ingest time, because they matched almost every query and wasted top-k slots.
- **Deterministic chunk IDs**: re-ingesting the same file does not create duplicates.
- **Pluggable components**: embedder, vector store and LLM sit behind small interfaces. Tests run with fakes, so CI needs no API key and no GPU.

## Tech stack

Python · FastAPI · Qdrant · sentence-transformers · Gemini API (`google-genai`) · Streamlit · Docker Compose · pytest · GitHub Actions

## Quickstart

### Option A: local (no Docker)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # fill in GEMINI_API_KEY
# put your PDFs into data/docs/
python -m app.ingest --recreate
uvicorn app.api:app --reload                            # API docs: http://127.0.0.1:8000/docs
streamlit run ui/streamlit_app.py                       # in a second terminal
```
> In local mode Qdrant stores its data in `qdrant_data/` and only **one process** can open it at a time. Stop the API before running `app.ingest`, or upload files through the UI or the `/ingest` endpoint.

### Getting documents in bulk
```bash
python scripts/fetch_arxiv.py "retrieval augmented generation" --max 30   # research papers (PDF)
python scripts/fetch_wikipedia.py "makanan khas Indonesia" --max 40       # Wikipedia articles (.md)
```

### Option B: Docker Compose
```bash
cp .env.example .env
docker compose up --build
# UI: http://127.0.0.1:8501 · API: http://127.0.0.1:8000/docs · Qdrant: http://localhost:6333/dashboard
```

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | status, number of indexed chunks, LLM model |
| GET | `/sources` | list of indexed documents |
| POST | `/ask` | `{"question": "...", "history": [...], "source": "optional.pdf"}` → answer + sources + latency |
| POST | `/ingest` | upload files (multipart) to index |

## Evaluation

**Setup.** 10 hand-written questions about Lewis et al. (2020), the original RAG paper, inside a corpus of 21 RAG papers that frequently describe and cite it. Each question has a reference answer, the page(s) where the answer appears, and an **evidence phrase** copied from the paper (e.g. `BART-large`, `21M documents`).

- **Retrieval:** Hit@5 and MRR at **chunk level**: a retrieved chunk only counts if it is from the right file and page **and contains the evidence phrase**.
- **Answers:** LLM-as-judge scores **faithfulness** (is every claim supported by the retrieved context? an honest "not found" counts as faithful) and **correctness** (does it match the reference answer?), 1–5.
- Every run is logged with its full config to `eval/history.csv`, and per-question details are archived in `eval/runs/`.

```bash
python -m eval.run_eval --k 5 --retrieval dense --no-rerank --note "my-experiment"   # retrieval only, no API calls
python -m eval.run_eval --k 5 --retrieval hybrid --judge --note "my-experiment"      # + answer quality
```

### Results (chunk level)

Embeddings: `multilingual-e5-small` · chunks: 900 chars / 150 overlap · laptop CPU, no GPU.

| Retrieval | Re-ranker | Hit@5 | MRR | Retrieval latency |
|---|---|---|---|---|
| Dense | – | 0.70 | 0.50 | 60 ms |
| Hybrid (dense + BM25, RRF) | – | 0.70 | 0.50 | 52 ms |
| Dense | cross-encoder, 20 → 5 | 0.80 | 0.49 | 2,940 ms |
| Hybrid | cross-encoder, 20 → 5 | 0.80 | 0.49 | 3,017 ms |

Answer quality (hybrid, no re-ranker, `gemini-3.5-flash-lite` as answerer and judge): **faithfulness 5.0 / 5, correctness 3.8 / 5**.

### Findings

1. **How you measure changes the conclusion.** The same system scored Hit@5 = 0.90 when only the *file* had to match, 0.70 when the *page* had to match, and the ranking of configs changed at the stricter *chunk* level. At page level, hybrid search looked clearly better (MRR 0.60 vs 0.43); at chunk level it is tied with dense: BM25 found the right page more often, but not the chunk that holds the answer.
2. **The re-ranker recovers one question, at ~50× the latency.** It is the only config that finds the "document encoder" answer, but MRR does not improve and retrieval goes from ~60 ms to ~3 s on CPU. For this corpus it is not worth enabling by default.
3. **All remaining errors are retrieval errors, not hallucinations.** Faithfulness is 5.0 on every question: when the answer chunk is missing, the model says so instead of answering from memory. The three failing questions (generator model, document-encoder training, evaluation tasks) fail because their answer chunk never reaches the top 5.
4. **The differences between configs are within noise.** Every difference in the table above is one question out of ten, and repeated runs of the same config moved correctness by up to 0.2. A larger, multi-paper question set is needed before tuning further.
5. **Data hygiene mattered more than any model.** Dropping reference-list chunks (together with adding the original paper) took the first test questions from 0/3 to 3/3 correct; a duplicated paper (left behind by a renamed file) silently skewed one round of results until the ingest step was made idempotent.
6. **Citations in questions mislead keyword search.** "Lewis et al. (2020)" pulled BM25 towards papers *citing* Lewis et al.; stripping citations from the keyword query fixed that ranking, although, as finding 1 shows, the right page was still not always the right chunk.

**Limitations.** Only 10 questions, all about one paper, so all numbers are indicative only. The same model answers and judges (possible self-bias). Citation stripping and the evidence phrases were designed while looking at this question set, so they should be validated on new questions.

## Tests
```bash
pytest -q
```

## Roadmap
- [x] Hybrid search (BM25 + dense, RRF) with citation stripping
- [x] Re-ranker (cross-encoder) after retrieval
- [ ] Larger eval set (30+ questions across several papers) — the main bottleneck now
- [ ] Contextual chunk headers for *embeddings* (title prepended before embedding, not only in the prompt)
- [ ] Streaming responses
- [ ] Table extraction from PDFs
- [ ] Deploy to Cloud Run / HF Spaces

## Project structure
```
app/        config, chunking, embeddings, vectorstore, llm, rag pipeline, ingest CLI, FastAPI
ui/         Streamlit chat interface
eval/       question set + evaluation script
tests/      unit & API tests with fake embedder / LLM / re-ranker (no API key or GPU needed)
scripts/    bulk download from arXiv and Wikipedia
```
