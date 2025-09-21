# ingest_sheets.py
import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from google.oauth2.service_account import Credentials
from gspread_pandas import Spread, Client
import faiss
import numpy as np

# Load env
load_dotenv()

# Setup OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Setup Google Sheets
def load_google_sheets():
    creds = Credentials.from_service_account_file(
        os.getenv("GOOGLE_APPLICATION_CREDENTIALS"),
        scopes=["https://www.googleapis.com/auth/spreadsheets"]
    )
    gc = Client(creds=creds)
    spread = Spread(os.getenv("SHEET_NAME"), client=gc)
    df = spread.sheet_to_df(sheet=os.getenv("SHEET_TAB", "docs"), index=False)
    return df

# Buat embedding pakai OpenAI
def embed_text(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return [d.embedding for d in response.data]

# Bangun FAISS cache (vector index)
def build_cache(df):
    embeddings = embed_text(df["question"].tolist())
    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype("float32"))
    return index, df

# Cari jawaban
def search(query, index, df, k=3):
    q_emb = embed_text([query])
    D, I = index.search(np.array(q_emb).astype("float32"), k)
    results = df.iloc[I[0]]
    return results
