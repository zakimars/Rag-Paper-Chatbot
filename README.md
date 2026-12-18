# 📚 Research Paper Chatbot

**Ask questions about 21 AI research papers, and get answers you can check.**

![Demo: the chatbot answers a question and shows the paper and page it used](docs/demo.gif)

## What it does

- You ask a question, in **English or Indonesian**.
- The chatbot searches 21 research papers, finds the passages that answer your question, and writes an answer **using only those passages**.
- Every answer shows **which paper and which page** it came from, so you can check it yourself.
- If the papers don't contain the answer, it says **"not found"** instead of making something up.

## Why I built this

<!-- Draft: feel free to rewrite in your own words -->
AI chatbots answer confidently from memory, and sometimes they are wrong without any warning. With research papers, which are long, technical and often quote each other, that is a real problem: you can't tell a correct answer from an invented one. I wanted to build an assistant that only answers from the documents it is given, shows its sources, and admits when it doesn't know. Then I wanted to measure, honestly, how often it actually gets things right.

## How it works, in plain words

Think of it as a careful librarian:

1. **Prepares the library.** Each paper is cut into short passages (about a paragraph each), and every passage is filed by its *meaning*, not just its words.
2. **Searches.** When you ask something, it pulls the 20 passages closest in meaning to your question.
3. **Double-checks.** A second, more careful AI model rereads those 20 passages and keeps the best 5.
4. **Answers.** An AI writes the answer from those 5 passages only, and cites the paper and page for each claim.

```mermaid
flowchart LR
    P[21 research papers] --> L[Cut into short passages<br/>and file them by meaning]
    Q[Your question] --> S[Find the 20 passages<br/>closest in meaning]
    L --> S
    S --> C[Double-check:<br/>keep the best 5]
    C --> A[AI writes the answer<br/>from those 5 only]
    A --> R[Answer with<br/>paper and page]
```

## Does it work? How I tested it

I wrote a **30-question exam** about 6 of the papers. For every question I recorded the correct answer and the exact sentence in the paper that proves it. Then I graded the chatbot.

| What was measured | Result |
|---|---|
| Questions where it found the passage containing the answer | **23 of 30 (77%)** |
| Answers that stuck to the sources, with no made-up facts | **30 of 30** |
| Correctness of the answers, graded from 1 to 5 | **4.3 / 5** (measured before the double-check step was added) |
| Time to find the passages, on a normal laptop | about 3 seconds |

## What I learned

1. **A small test can lead to the wrong decision.** With 10 questions, the double-check step looked useless and almost got removed. With 30 questions, it turned out to be the biggest improvement: from 60% to 77% of questions answered from the right passage.
2. **How you grade matters as much as what you build.** A loose test ("did it open the right paper?") scored 90%. A strict test ("did it find the exact passage with the answer?") scored 70%, and showed where the real problems were.
3. **Clean data beats clever models.** Bibliography pages and an accidentally duplicated paper caused more wrong answers than any choice of AI model.
4. **Saying "I don't know" is a feature.** The chatbot never invented an answer. Every remaining mistake is a case where it didn't find the right passage, which tells me exactly what to improve next.

## Words used on this page

| Word | Meaning |
|---|---|
| **RAG** (retrieval-augmented generation) | "Look it up first, then answer": the AI searches documents before writing, instead of answering from memory |
| **Passage / chunk** | A short piece of a document, about one paragraph |
| **Embedding** | A list of numbers that captures the *meaning* of a passage, so passages with similar meaning can be found together |
| **Re-ranker** | The "double-check" model that rereads the candidate passages and picks the best ones |
| **LLM** | Large language model: the AI that writes the answer (here, Google Gemini) |
| **Hallucination** | When an AI states something that isn't true or isn't in its sources |

## Ringkasan (Bahasa Indonesia)

Chatbot ini menjawab pertanyaan tentang 21 paper riset AI, dalam bahasa Indonesia atau Inggris. Jawabannya hanya diambil dari isi paper, selalu menyebut paper dan halaman sumbernya, dan menjawab "tidak ditemukan" kalau informasinya memang tidak ada. Saya mengujinya dengan 30 soal: bagian yang berisi jawaban berhasil ditemukan untuk 23 soal (77%), dan chatbot tidak pernah mengarang jawaban.

## Built with

Python · **FastAPI** (web API) · **Qdrant** (search database) · **sentence-transformers** (meaning-based search and the double-check model) · **Google Gemini** (writes the answers) · **Streamlit** (chat interface) · Docker · 67 automated tests with GitHub Actions

---

## Technical details

The sections below are for engineers who want to know how it is built and evaluated. Click a heading to expand it.

<details>
<summary><b>Architecture and design decisions</b></summary>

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

</details>

<details>
<summary><b>Full evaluation: method, results and findings</b></summary>

**Setup.** 30 hand-written questions (Indonesian and English) about 6 papers in a corpus of 21 RAG papers: 10 about Lewis et al. (2020), the original RAG paper that most other papers cite, and 4 each about FLARE, R2AG, VISA, GFM-RAG and a study of chunking strategies. Every question has a reference answer, the page(s) of the answer, and an **evidence phrase** copied from the paper (e.g. `BART-large`, `8M parameters`), verified against the chunked PDF.

- **Retrieval:** Hit@5 and MRR at **chunk level**: a retrieved chunk counts only if it is from the right file and page **and contains the evidence phrase**.
- **Answers:** LLM-as-judge scores **faithfulness** (is every claim supported by the retrieved context? an honest "not found" counts as faithful) and **correctness** (does it match the reference?), 1–5.
- **Significance:** configs are compared question by question with a two-sided sign test.
- Every run is logged with its config in `eval/history.csv`; per-question results are archived in `eval/runs/`.

```bash
python -m eval.run_eval --k 5 --retrieval dense --no-rerank --note "my-experiment"   # retrieval only, no API calls
python -m eval.run_eval --k 5 --retrieval dense --judge --note "my-experiment"       # + answer quality
```

#### Results (30 questions, chunk level)

Embeddings: `multilingual-e5-small` · chunks: 900 chars / 150 overlap · laptop CPU, no GPU.

| Retrieval | Re-ranker | Hit@5 | MRR | Retrieval latency |
|---|---|---|---|---|
| Dense | – | 0.60 | 0.38 | 29 ms |
| Hybrid (dense + BM25, RRF) | – | 0.53 | 0.36 | 28 ms |
| **Dense** | **cross-encoder, 20 → 5** | **0.77** | **0.52** | 2,881 ms |
| Hybrid | cross-encoder, 20 → 5 | 0.77 | 0.52 | 3,823 ms |

Paired comparison (questions fixed / broken):

| Change | Fixed | Broken | Sign test |
|---|---|---|---|
| Dense → + re-ranker | 5 | 0 | p = 0.06 |
| Hybrid → + re-ranker | 7 | 0 | p = 0.02 |
| Dense → hybrid | 2 | 4 | p = 0.69 (no difference) |

Answer quality (hybrid, no re-ranker, `gemini-3.5-flash-lite` as answerer and judge): **faithfulness 5.0 / 5, correctness 4.3 / 5** (30/30 judged).

**Default configuration:** dense retrieval + cross-encoder re-ranker. It is the best-scoring setup; the ~3 s re-ranking cost is acceptable next to the LLM call itself.

#### Findings

1. **A larger test set reversed the conclusion about the re-ranker.** On the first 10 questions, the re-ranker changed only one answer and looked not worth its latency. On 30 questions it fixes 5–7 questions without breaking any (Hit@5 0.60 → 0.77, MRR 0.38 → 0.52) and is the only change that is statistically meaningful. With 10 questions, every difference was one question, too small to tell apart from noise.
2. **Hybrid search did not help on this corpus.** BM25 + RRF fixed 2 questions and broke 4 compared with dense retrieval alone. A likely reason: most questions are in Indonesian while the papers are in English, so exact keyword overlap is limited to technical terms.
3. **How you measure changes the conclusion, in both directions.** File-level matching gave Hit@5 = 0.90 and page-level 0.70 on the same 10 questions; at page level hybrid looked clearly better, at chunk level it was not. In the other direction, the chunk-level metric is sometimes *too* strict: in 8 of 30 judged questions the evidence chunk was missed, yet the answer was correct, because the same fact also appears in another chunk (e.g. the abstract).
4. **Remaining errors are retrieval errors, not hallucinations.** Faithfulness is 5.0 on every question: when the answer chunk is missing, the model says so instead of answering from memory. The hardest cases are specific details stated once in a paper (Lewis et al.'s generator model, FLARE's base LM).
5. **Data hygiene mattered.** Dropping reference-list chunks (together with adding the original paper) took the first test questions from 0/3 to 3/3 correct; a duplicated paper left behind by a renamed file silently skewed one round of experiments until ingest was made idempotent.
6. **Citations in questions mislead keyword search.** "Lewis et al. (2020)" pulled BM25 towards papers *citing* Lewis et al.; the keyword query now strips author-year citations.

**Limitations.** 30 questions over 6 papers is still small, so treat the numbers as indicative. The same model answers and judges (possible self-bias). The evidence phrases and citation stripping were designed while looking at the questions.

</details>

<details>
<summary><b>Run it yourself</b></summary>

#### Option A: local (no Docker)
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

#### Getting documents in bulk
```bash
python scripts/fetch_arxiv.py "retrieval augmented generation" --max 30   # research papers (PDF)
python scripts/fetch_wikipedia.py "makanan khas Indonesia" --max 40       # Wikipedia articles (.md)
```

#### Option B: Docker Compose
```bash
cp .env.example .env
docker compose up --build
# UI: http://127.0.0.1:8501 · API: http://127.0.0.1:8000/docs · Qdrant: http://localhost:6333/dashboard
```

#### Deploy a public demo (Hugging Face Spaces)

The folder `hf_space/` holds the two files for a Docker Space: copy `README.md` and `Dockerfile` into a new Space and add `GEMINI_API_KEY` as a secret. At build time the Space clones this repository, downloads the 21 papers listed in `scripts/papers.txt` from arXiv and builds the index. Demo mode (`DEMO_MODE=1`) disables uploads and limits questions per visitor and per day, to protect the API quota.

#### API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | status, number of indexed chunks, LLM model |
| GET | `/sources` | list of indexed documents |
| POST | `/ask` | `{"question": "...", "history": [...], "source": "optional.pdf"}` → answer + sources + latency |
| POST | `/ingest` | upload files (multipart) to index |

</details>

<details>
<summary><b>Tests, project structure and roadmap</b></summary>

#### Tests

```bash
pytest -q
```

#### Project structure

```
app/        config, chunking, embeddings, vectorstore, llm, rag pipeline, ingest CLI, FastAPI
ui/         Streamlit chat interface
eval/       question set + evaluation script
tests/      unit & API tests with fake embedder / LLM / re-ranker (no API key or GPU needed)
scripts/    bulk download from arXiv and Wikipedia
```

#### Roadmap

- [x] Hybrid search (BM25 + dense, RRF) with citation stripping
- [x] Re-ranker (cross-encoder) after retrieval
- [x] Larger eval set: 30 questions over 6 papers, with paired significance tests
- [ ] Eval questions with several accepted evidence phrases (a fact can appear in more than one chunk)
- [ ] Contextual chunk headers for *embeddings* (title prepended before embedding, not only in the prompt)
- [ ] Streaming responses
- [ ] Table extraction from PDFs
- [ ] Deploy to Cloud Run / HF Spaces

</details>
