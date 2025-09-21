import streamlit as st
import traceback
import time  # ✅ ditambahkan
from PyPDF2 import PdfReader
from docx import Document
from hybrid_search import hybrid_search, get_query_embedding
from fallback_client import HybridLLM

st.set_page_config(page_title="AI Test", page_icon="🤖", layout="wide")

st.title("🤖 Customer Service")

llm = HybridLLM()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Tombol clear chat
if st.button("🗑️ Clear Chat"):
    st.session_state.chat_history = []
    st.rerun()

uploaded_file = st.file_uploader("📂 Upload file (PDF / DOCX / TXT)", type=["pdf", "docx", "txt"])
document_text = ""

if uploaded_file:
    if uploaded_file.type == "application/pdf":
        pdf = PdfReader(uploaded_file)
        document_text = "\n".join([page.extract_text() for page in pdf.pages if page.extract_text()])
    elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        doc = Document(uploaded_file)
        document_text = "\n".join([p.text for p in doc.paragraphs])
    elif uploaded_file.type == "text/plain":
        document_text = uploaded_file.read().decode("utf-8")

# Tampilkan history chat
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input user
if prompt := st.chat_input("Tulis pertanyaanmu..."):
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        # Tambahkan konteks dokumen (jika ada)
        if document_text:
            query_with_doc = f"{prompt}\n\nKonteks dokumen:\n{document_text[:1000]}"
        else:
            query_with_doc = prompt

        query_emb = get_query_embedding(llm.embed, prompt)
        results = hybrid_search(query_emb, prompt, top_k=3)

        # Jawaban AI
        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = ""
            answer = llm.ask(query_with_doc)

            # Animasi ketikan
            for chunk in answer.split():
                full_response += chunk + " "
                placeholder.markdown(full_response + "▌")
                time.sleep(0.03)  # ✅ ganti st.sleep dengan time.sleep
            placeholder.markdown(full_response)

        st.session_state.chat_history.append({"role": "assistant", "content": full_response})

    except Exception:
        st.error("❌ Terjadi error saat mencari jawaban")
        st.code(traceback.format_exc())
