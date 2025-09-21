# fallback_client.py
import os
from dotenv import load_dotenv
load_dotenv()

# OpenAI (new SDK)
try:
    from openai import OpenAI, RateLimitError, AuthenticationError, OpenAIError
except Exception:
    OpenAI = None
    RateLimitError = AuthenticationError = OpenAIError = Exception

# Google Gemini SDK
try:
    import google.generativeai as genai
except Exception:
    genai = None

# Groq SDK
try:
    from groq import Groq
except Exception:
    Groq = None

class HybridLLM:
    def __init__(self):
        self.openai_key = os.getenv("OPENAI_API_KEY")
        self.gemini_key = os.getenv("GOOGLE_API_KEY")
        self.groq_key = os.getenv("GROQ_API_KEY")

        self.openai_client = OpenAI(api_key=self.openai_key) if (OpenAI and self.openai_key) else None
        if genai and self.gemini_key:
            genai.configure(api_key=self.gemini_key)
            self.gemini_model_name = os.getenv("GEMINI_MODEL", "gemini-pro")
        else:
            self.gemini_model_name = None

        self.groq_client = Groq(api_key=self.groq_key) if (Groq and self.groq_key) else None

    def _build_prompt(self, query: str, document_text: str|None) -> tuple:
        system = (
            "You are an assistant that answers in Indonesian. Use the provided document context (between <DOC> tags) when relevant. "
            "If the answer is not in the document, say clearly 'Maaf, saya tidak menemukan informasi tersebut dalam dokumen.' "
            "Do not hallucinate facts that are not supported by the document."
        )
        if document_text:
            # Truncate document to avoid token explosion
            doc = document_text[:3200]
            user = f"{query}\n\n<DOC>\n{doc}\n</DOC>\n\nAnswer in Indonesian and be concise."
        else:
            user = f"{query}\n\nAnswer in Indonesian and be concise."
        return system, user

    def ask(self, query: str, document_text: str|None = None, temperature: float = 0.2, model: str | None = None):
        """
        Try OpenAI -> Gemini -> Groq. Returns tuple (answer_text, provider_name).
        """
        system, user_message = self._build_prompt(query, document_text)
        # 1) OpenAI
        if self.openai_client:
            try:
                model_to_use = model or os.getenv("OPENAI_MODEL", "gpt-4o")
                resp = self.openai_client.chat.completions.create(
                    model=model_to_use,
                    messages=[{"role":"system","content":system},{"role":"user","content":user_message}],
                    temperature=temperature,
                )
                answer = resp.choices[0].message.content
                return answer, "openai"
            except (RateLimitError, AuthenticationError, OpenAIError) as e:
                # log and fallthrough
                print("⚠️ OpenAI error:", str(e))

        # 2) Gemini (Google)
        if genai and self.gemini_key:
            try:
                model_name = self.gemini_model_name or "gemini-pro"
                model = genai.GenerativeModel(model_name)
                resp = model.generate_content(user_message)
                # resp.text usually contains the string
                answer = getattr(resp, "text", None) or str(resp)
                return answer, "gemini"
            except Exception as e:
                print("⚠️ Gemini error:", str(e))

        # 3) Groq
        if self.groq_client:
            try:
                groq_model = model or os.getenv("GROQ_MODEL", "mixtral-8x7b-32768")
                resp = self.groq_client.chat.completions.create(
                    model=groq_model,
                    messages=[{"role":"user","content": user_message}]
                )
                answer = resp.choices[0].message.content
                return answer, "groq"
            except Exception as e:
                print("⚠️ Groq error:", str(e))

        # If all fail:
        return "❌ Semua provider gagal atau belum dikonfigurasi. Pastikan API key diatur di .env", "none"