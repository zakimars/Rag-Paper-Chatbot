# Dockerfile untuk Hugging Face Space (salin file ini ke Space, bukan dipakai langsung dari repo ini).
# Saat build: kode diambil dari GitHub, 21 paper diunduh dari arXiv, lalu diindeks.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face menjalankan container sebagai user ID 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR $HOME/app

# Ganti nilai ini (mis. tanggal hari ini) untuk memaksa Space mengambil kode terbaru dari GitHub
ARG CODE_VERSION=2026-12-18
RUN echo "code version: ${CODE_VERSION}" \
    && git clone --depth 1 https://github.com/zakimars/rag-paper-chatbot.git .

# torch versi CPU (jauh lebih kecil), lalu library lain
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Konfigurasi demo (API key Gemini diisi lewat Settings > Secrets: GEMINI_API_KEY)
ENV LLM_MODEL=gemini-3.5-flash-lite \
    EMBEDDING_MODEL=intfloat/multilingual-e5-small \
    RERANKER_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 \
    RERANK_CANDIDATES=20 \
    RETRIEVAL_MODE=dense \
    DEMO_MODE=1 \
    DEMO_MAX_QUESTIONS=10 \
    DEMO_DAILY_LIMIT=200

# Unduh paper dari arXiv, bangun indeks, dan unduh model re-ranker sekarang supaya start cepat
RUN python scripts/fetch_arxiv.py --ids-file scripts/papers.txt --out data/docs --strict \
    && python -m app.ingest --recreate \
    && python -c "from sentence_transformers import CrossEncoder; CrossEncoder('${RERANKER_MODEL}')"

EXPOSE 7860
CMD ["bash", "scripts/start_space.sh"]
