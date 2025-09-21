# document_tools.py
from PyPDF2 import PdfReader
def read_pdf_text(path):
    reader = PdfReader(path)
    texts = []
    for p in reader.pages:
        texts.append(p.extract_text() or "")
    return "\n".join(texts)

def chunk_text(text, chunk_size_words=300, overlap=50):
    tokens = text.split()
    chunks = []
    i = 0
    while i < len(tokens):
        chunk = " ".join(tokens[i:i+chunk_size_words])
        chunks.append(chunk)
        i += chunk_size_words - overlap
    return chunks
