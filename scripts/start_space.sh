#!/usr/bin/env bash
# Menjalankan API (internal, port 8000) dan UI Streamlit (publik, port 7860) dalam satu container.
# Dipakai oleh Hugging Face Space; bisa juga dicoba di Linux/Mac: bash scripts/start_space.sh
set -euo pipefail

PORT="${PORT:-7860}"

uvicorn app.api:app --host 127.0.0.1 --port 8000 &
API_PID=$!

# Tunggu sampai API siap (model embedding & re-ranker dimuat saat startup)
for i in $(seq 1 120); do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" 2>/dev/null; then
    echo "API siap setelah ${i} detik"
    break
  fi
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "API berhenti sebelum siap" >&2
    exit 1
  fi
  sleep 1
done

exec streamlit run ui/streamlit_app.py \
  --server.port "$PORT" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --browser.gatherUsageStats false
