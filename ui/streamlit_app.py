"""UI chat sederhana. Jalankan: streamlit run ui/streamlit_app.py"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Research Paper Chatbot", page_icon="📚", layout="wide")
st.title("📚 Research Paper Chatbot")
st.caption("Tanya apa saja tentang 21 paper riset AI. Jawaban hanya diambil dari isi paper, "
           "lengkap dengan nama paper dan halamannya. Kalau tidak ada di paper, chatbot akan bilang tidak tahu.")

# Contoh pertanyaan untuk dicoba (juga dipakai saat merekam demo)
EXAMPLES = [
    "Apa perbedaan RAG-Sequence dan RAG-Token?",
    "Berapa jumlah dokumen Wikipedia yang dipakai sebagai knowledge source?",
    "What dataset is used for the fact verification task?",
    "Siapa presiden Indonesia saat ini?",
]

with st.sidebar:
    st.header("Dokumen")
    try:
        health = requests.get(f"{API_URL}/health", timeout=60).json()
        st.success(f"API aktif · {health['chunks']} chunk · {health['model']}")
        sources = requests.get(f"{API_URL}/sources", timeout=60).json()["sources"]
    except Exception as e:  # noqa: BLE001
        st.error(f"API tidak bisa dihubungi: {e}")
        st.stop()

    demo_mode = health.get("demo_mode", False)
    max_questions = health.get("max_questions_per_session", 0)
    selected = st.selectbox("Cari di", ["Semua dokumen", *sources])
    # Di mode demo publik, pengunjung tidak boleh menambah dokumen
    uploads = None if demo_mode else st.file_uploader(
        "Tambah dokumen (PDF/TXT/MD)", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if uploads and st.button("Ingest"):
        with st.spinner("Memproses dokumen..."):
            files = [("files", (u.name, u.getvalue())) for u in uploads]
            r = requests.post(f"{API_URL}/ingest", files=files, timeout=600)
        st.write(r.json())
        st.rerun()
    if st.button("Hapus percakapan"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "asked" not in st.session_state:
    st.session_state.asked = 0  # tidak ikut di-reset oleh "Hapus percakapan"

limit_reached = bool(max_questions) and st.session_state.asked >= max_questions


def render_sources(srcs: list[dict]) -> None:
    if not srcs:
        return
    with st.expander(f"Sumber ({len(srcs)})"):
        for s in srcs:
            st.markdown(f"**[{s['n']}] {s['source']}** — hal. {s['page']} · skor {s['score']:.3f}")
            st.caption(s["snippet"] + "…")


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        render_sources(m.get("sources", []))

if not st.session_state.messages and "pending" not in st.session_state and not limit_reached:
    st.markdown("**Coba tanyakan:**")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        if col.button(example, use_container_width=True):
            st.session_state.pending = example
            st.rerun()

if limit_reached:
    st.info(f"Demo ini dibatasi {max_questions} pertanyaan per pengunjung untuk menghemat kuota API. "
            "Kode lengkapnya ada di GitHub dan bisa dijalankan sendiri.")
typed = st.chat_input("Tanyakan sesuatu tentang paper...", disabled=limit_reached)
q = typed or st.session_state.pop("pending", None)
if q and not limit_reached:
    st.session_state.asked += 1
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Mencari jawaban..."):
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
            payload = {"question": q, "history": history,
                       "source": None if selected == "Semua dokumen" else selected}
            r = requests.post(f"{API_URL}/ask", json=payload, timeout=120)
        if r.ok:
            data = r.json()
            st.markdown(data["answer"])
            render_sources(data["sources"])
            st.caption(f"⏱ {data['latency_ms']} ms")
            st.session_state.messages.append(
                {"role": "assistant", "content": data["answer"], "sources": data["sources"]}
            )
            if max_questions and st.session_state.asked >= max_questions:
                st.rerun()  # langsung tampilkan info batas dan kunci kotak input
        else:
            try:
                st.error(r.json().get("detail", r.text))
            except ValueError:
                st.error(r.text)
