import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import fuzz
import requests
import os
from dotenv import load_dotenv

load_dotenv()

CACHE = "embeddings_cache.npz"

# --- Load cache embeddings dengan aman ---
if os.path.exists(CACHE):
    try:
        data = np.load(CACHE, allow_pickle=True)
        IDS = data['ids']
        TEXTS = data['texts']
        METAS = data['metas']
        EMBS = data['embs']
    except Exception as e:
        print("⚠️ Gagal load embeddings_cache.npz:", e)
        IDS, TEXTS, METAS, EMBS = [], [], [], []
else:
    IDS, TEXTS, METAS, EMBS = [], [], [], []

# --- Fungsi untuk membuat embedding query ---
def get_query_embedding(embed_fn, query):
    try:
        emb = embed_fn(query)
        if len(emb.shape) == 1:
            emb = emb.reshape(1, -1)
        return emb
    except Exception as e:
        print("⚠️ Gagal membuat embedding:", e)
        return np.zeros((1, 768))  # fallback dimensi default

# --- Fungsi browsing fallback ---
def web_search(query, num_results=3):
    tavily_key = os.getenv("TAVILY_API_KEY")
    if not tavily_key:
        return "⚠️ Tavily API key belum diset di .env"

    url = "https://api.tavily.com/search"
    payload = {"api_key": tavily_key, "query": query, "num_results": num_results}

    try:
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        results = []
        for r in data.get("results", []):
            results.append(f"{r['title']}: {r['snippet']} (URL: {r['url']})")
        return "\n".join(results) if results else "❌ Tidak ada hasil dari browsing."
    except Exception as e:
        return f"❌ Error saat browsing: {e}"

# --- Fungsi hybrid search ---
def hybrid_search(query_emb, query_text, top_k=5, alpha=0.7, beta=0.3, use_browsing=True):
    # fallback langsung ke web jika database kosong
    if len(IDS) == 0 or EMBS.size == 0:
        return [{
            "id": "web",
            "question": query_text,
            "answer": web_search(query_text),
            "category": "web",
            "source": "tavily",
            "vector_sim": 0.0,
            "text_score": 0.0,
            "hybrid_score": 0.0
        }]

    try:
        sims = cosine_similarity(query_emb, EMBS)[0]
        text_scores = np.array([fuzz.partial_ratio(query_text, t) for t in TEXTS], dtype=float) / 100.0

        # Normalisasi aman
        vec_norm = np.zeros_like(sims) if sims.max() == sims.min() else (sims - sims.min()) / (sims.max() - sims.min())
        txt_norm = np.zeros_like(text_scores) if text_scores.max() == text_scores.min() else (text_scores - text_scores.min()) / (text_scores.max() - text_scores.min())

        hybrid = alpha * vec_norm + beta * txt_norm
        idx = np.argsort(hybrid)[::-1][:top_k]

        results = []
        for i in idx:
            meta = METAS[i].item() if METAS[i].size else {}
            results.append({
                "id": IDS[i].item() if hasattr(IDS[i], 'item') else IDS[i],
                "question": TEXTS[i].item() if hasattr(TEXTS[i], 'item') else TEXTS[i],
                "answer": meta.get("answer", ""),
                "category": meta.get("category", ""),
                "source": meta.get("source", ""),
                "vector_sim": float(vec_norm[i]),
                "text_score": float(txt_norm[i]),
                "hybrid_score": float(hybrid[i])
            })

        # fallback ke web jika skor rendah
        if use_browsing and (len(results) == 0 or results[0]["hybrid_score"] < 0.3):
            return [{
                "id": "web",
                "question": query_text,
                "answer": web_search(query_text),
                "category": "web",
                "source": "tavily",
                "vector_sim": 0.0,
                "text_score": 0.0,
                "hybrid_score": 0.0
            }]

        return results

    except Exception as e:
        print("⚠️ Error hybrid_search:", e)
        return [{
            "id": "web",
            "question": query_text,
            "answer": web_search(query_text),
            "category": "web",
            "source": "tavily",
            "vector_sim": 0.0,
            "text_score": 0.0,
            "hybrid_score": 0.0
        }]