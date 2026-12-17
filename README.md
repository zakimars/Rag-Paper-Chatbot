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
    A[PDF / TXT / MD] --> B[Parse & clean<br/>pypdf]
    B --> C[Recursive chunking<br/>900 chars, 150 overlap]
    C --> D[Embeddings<br/>multilingual-e5-small]
    D --> E[(Qdrant<br/>vector DB)]
    Q[User question] --> F[Query embedding]
    F --> E
    E -->|top-20 candidates + score threshold| R[Cross-encoder re-ranker<br/>mMiniLMv2 multilingual]
    R -->|top-5| G[Prompt builder<br/>context + history]
    G --> H[Gemini LLM]
    H --> I[Answer + citations]
    I --> UI[Streamlit chat UI]
    subgraph FastAPI
      F
      R
      G
      H
    end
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

**Setup.** 10 hand-written questions about Lewis et al. (2020), the original RAG paper, inside a corpus of 21 RAG papers that frequently describe and cite it. Each question has a reference answer and the **page(s)** where the answer appears.

- **Retrieval:** Hit@5 and MRR at **page level** (the retrieved chunk must come from the correct page, not just the correct file).
- **Answers:** LLM-as-judge scores **faithfulness** (is every claim supported by the retrieved context?) and **correctness** (does it match the reference answer?), 1–5.
- Every run is logged with its full config to `eval/history.csv`.

```bash
python -m eval.run_eval --k 5                                   # retrieval only (no API calls)
python -m eval.run_eval --k 5 --judge --note "my-experiment"    # + answer quality
python -m eval.run_eval --k 5 --judge --no-rerank               # disable the re-ranker
```

### Results

Answer and judge model: `gemini-3.5-flash-lite` · embeddings: `multilingual-e5-small` · chunks: 900 chars / 150 overlap.

| Config | Hit@5 (page) | MRR (page) | Faithfulness | Correctness | Retrieval latency |
|---|---|---|---|---|---|
| Dense retrieval only | 0.70 | 0.43 | 5.0 | 4.4 | **37 ms** |
| + cross-encoder re-ranker (20 → 5) | **0.80** | **0.49** | 5.0 | **4.6** | 4,875 ms |

### Findings

1. **File-level metrics were misleading.** Scoring only "was the right file retrieved?" gave Hit@5 = 0.90. Scoring at page level dropped it to 0.70: in several cases the right paper was retrieved but the chunk did not contain the answer, and the model correctly replied "not found".
2. **The re-ranker helps, at a high cost.** It raised Hit@5 from 0.70 to 0.80 and MRR from 0.43 to 0.49, and fixed one question (document-encoder training, correctness 3 → 5). But retrieval became ~130× slower on a laptop CPU (37 ms → 4.9 s per query).
3. **A re-ranker cannot recover what the first stage misses.** "Which generator did Lewis et al. use?" failed in both configs: the answer chunk (page 3, "BART-large") was not among the top-20 dense candidates, because papers that *cite* Lewis et al. match the phrase "Lewis et al." better than the original paper does. Exact-term matching (BM25 hybrid search) or query rewriting is the next fix.
4. **Faithfulness stayed at 5.0.** When the right context was missing, the model said so instead of answering from memory.
5. **Cleaning the data mattered.** Before the reference-list filter, bibliography chunks often filled the top-5; after adding it and the original paper, answers to the first three test questions went from 0/3 to 3/3 correct (asked one question per message).
6. **Ambiguous questions fail in a multi-paper corpus.** "How is RAG evaluated?" matches every paper; naming the paper raised file-level Hit@5 from 0.80 to 0.90.

**Limitations.** Only 10 questions, all about one paper; the same model answers and judges (possible self-bias); repeated runs of the same config varied by about ±0.2 in correctness, so small differences are not significant.

## Tests
```bash
pytest -q
```

## Roadmap
- [ ] Hybrid search (BM25 + dense) for exact terms (model names, author names)
- [x] Re-ranker (cross-encoder) after retrieval
- [ ] Larger eval set (30+ questions across several papers)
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
