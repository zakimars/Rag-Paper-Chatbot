# Panduan Menjalankan (Windows)

Semua perintah dijalankan **di terminal**, dari folder `rag-chatbot`. Jangan pakai tombol ▶ di VS Code.

## Setup (sekali saja)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```
- Kalau `activate` ditolak PowerShell: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, lalu ulangi.
- Buka `.env`, lalu isi `GEMINI_API_KEY` (buat gratis di https://aistudio.google.com/apikey).

## Setiap membuka terminal baru
```
.venv\Scripts\activate
```
Pastikan muncul `(.venv)` di awal baris.

## 1. Ambil dokumen (pilih salah satu)
```
python scripts/fetch_arxiv.py "retrieval augmented generation" --max 20
python scripts/fetch_wikipedia.py "makanan khas Indonesia" --max 40
```
File tersimpan di `data\docs\`. Kamu juga bisa menaruh PDF/TXT/MD sendiri di folder itu.

## 2. Masukkan dokumen ke database
```
python -m app.ingest --recreate
```
`--recreate` menghapus isi database lama. **Matikan API (Ctrl+C) dulu** sebelum ingest.

## 3. Jalankan API (terminal 1)
```
uvicorn app.api:app --reload
```
Tunggu sampai muncul `Siap menerima request.`, lalu buka http://127.0.0.1:8000

## 4. Jalankan UI chat (terminal 2)
```
.venv\Scripts\activate
streamlit run ui/streamlit_app.py
```
UI terbuka di http://127.0.0.1:8501

## Error yang sering muncul
| Pesan | Penyebab & solusi |
|---|---|
| `No module named ...` | `(.venv)` belum aktif, atau script dijalankan dengan tombol ▶ VS Code |
| `Storage folder ... already accessed` | API masih jalan saat ingest. Matikan API dulu |
| `GEMINI_API_KEY belum di-set` | `.env` belum dibuat atau belum diisi |
| Gemini `404 model not found` | Ganti `LLM_MODEL` di `.env` (misalnya `gemini-3.5-flash-lite`) |
| Bot selalu menjawab "tidak menemukan" | Turunkan `MIN_SCORE` di `.env` (misalnya `0.7`), lalu restart API |
| PDF dilewati "tidak ada teks" | PDF hasil scan (gambar), pakai PDF lain |

## Cek kode masih utuh
```
pytest -q
```
