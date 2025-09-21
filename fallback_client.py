import os
import numpy as np
from openai import OpenAI as OpenAIClient
import google.generativeai as genai
from groq import Groq
from openai import RateLimitError, AuthenticationError

class HybridLLM:
    def __init__(self):
        # --- Load API keys ---
        self.openai_key = os.getenv("OPENAI_API_KEY")
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.google_key = os.getenv("GOOGLE_API_KEY")

        # --- Init clients ---
        self.openai = OpenAIClient(api_key=self.openai_key) if self.openai_key else None
        self.groq = Groq(api_key=self.groq_key) if self.groq_key else None
        if self.google_key:
            genai.configure(api_key=self.google_key)

        # --- Model aktif terbaru ---
        self.openai_model = "gpt-4o-mini"
        self.groq_model = "llama-3.3-70b-versatile"
        self.google_model = "gemini-2.5-flash"

    # --- Fungsi embed ---
    def embed(self, text, model="text-embedding-3-small"):
        if not self.openai:
            print("⚠️ OpenAI key tidak tersedia, embedding gagal")
            return np.zeros(1536)
        try:
            resp = self.openai.embeddings.create(model=model, input=text)
            return np.array(resp.data[0].embedding)
        except Exception as e:
            print("⚠️ Gagal embed:", e)
            return np.zeros(1536)

    # --- Fungsi ask AI ---
    def ask(self, prompt):
        # OpenAI
        if self.openai:
            try:
                resp = self.openai.chat.completions.create(
                    model=self.openai_model,
                    messages=[{"role": "user", "content": prompt}]
                )
                return resp.choices[0].message.content
            except Exception as e:
                print("❌ OpenAI gagal:", e)

        # Groq
        if self.groq:
            try:
                resp = self.groq.chat.completions.create(
                    model=self.groq_model,
                    messages=[{"role": "user", "content": prompt}]
                )
                return resp.choices[0].message.content
            except Exception as e:
                print("❌ Groq gagal:", e)

        # Google Gemini
        if self.google_key:
            try:
                model_g = genai.GenerativeModel(self.google_model)
                resp = model_g.generate_content(prompt)
                return getattr(resp, "text", "Google Gemini gagal")
            except Exception as e:
                print("❌ Google Gemini gagal:", e)

        return "❌ Semua provider gagal."