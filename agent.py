# agents.py
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Contoh agent: baca dokumen teks
def doc_reader(file_path):
    """Membaca isi dokumen txt sederhana"""
    if not os.path.exists(file_path):
        return "⚠️ File tidak ditemukan."
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

# Contoh agent: tanya ke LLM dengan konteks tambahan
def ask_with_context(query, context=""):
    prompt = f"""
    Kamu adalah chatbot AI. Jawab pertanyaan berikut dengan ramah.
    Pertanyaan: {query}
    Konteks tambahan: {context}
    """
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content
