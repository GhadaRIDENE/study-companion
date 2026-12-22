"""
Central configuration for the Agentic AI Study Companion.
Keep every path, model name, and tunable constant here so the rest
of the codebase never hardcodes them.
"""

from pathlib import Path
import os
from dotenv import load_dotenv

try:  # trust the Windows certificate store (needed behind HTTPS-inspecting antivirus/proxies)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

# ---- Paths -----------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# ---- Database ----------------------------------------------------------
DATABASE_URL = os.getenv("DATABASE_URL")
BOOTSTRAP_ADMIN_USERNAME = os.getenv("BOOTSTRAP_ADMIN_USERNAME", "").strip()
BOOTSTRAP_ADMIN_PASSWORD = os.getenv("BOOTSTRAP_ADMIN_PASSWORD", "")

# ---- NLP models (local, no external API calls) -----------------------
SPACY_MODEL = "en_core_web_sm"          # tokenization, lemmatization, sentence splitting
STEMMER_LANGUAGE = "english"            # NLTK SnowballStemmer (rule-based, no data download)

# Local embedding models (sentence-transformers, downloaded once from Hugging Face).
# Some models expect a short prefix on queries and/or passages; without it they
# retrieve worse than published, so the prefixes are part of the model choice.
# max_distance is the "I don't know" gate; each model spreads distances
# differently, so it is tuned per model with the benchmark threshold sweep.
EMBEDDING_MODELS = {
    "minilm": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "query_prefix": "",
        "passage_prefix": "",
        "max_distance": 0.60,  # 0.65 refused only 76% of out-of-scope questions (sweep 2026-10-17)
    },
    "bge-small": {
        "name": "BAAI/bge-small-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "passage_prefix": "",
        "max_distance": 0.30,
    },
    "e5-small": {
        "name": "intfloat/e5-small-v2",
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "max_distance": 0.145,  # e5 distances are compressed (~0.12-0.18); 0.145 refuses 88% OOS like bge (sweep 2026-11-13)
    },
}
# The app's model; switch with EMBEDDING_MODEL_KEY in .env (re-index after switching).
EMBEDDING_KEY = os.getenv("EMBEDDING_MODEL_KEY", "minilm")
EMBEDDING_MODEL = EMBEDDING_MODELS[EMBEDDING_KEY]["name"]

# Local LLM
# Local LLM (Ollama); override with LOCAL_LLM_MODEL in .env, e.g. llama3.2:3b
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "llama3.2:1b")
# ---- Chunking ----------------------------------------------------------
CHUNK_SIZE_TOKENS = 180
CHUNK_OVERLAP_TOKENS = 30

# ---- Vector store --------------------------------------------------------
VECTOR_COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION_NAME",
    "course_materials",
)
QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
COURSE_DOC_TYPES = ("pdf", "pptx", "notebook_markdown", "notebook_code")
TUTOR_DOC_TYPES = COURSE_DOC_TYPES + ("wikipedia", "web_page", "openalex")
MAX_RETRIEVAL_DISTANCE = 0.65  # fallback when a model has no tuned max_distance
# Search used by the tutor (knowledge_base/hybrid.py); override with RETRIEVAL_MODE in .env.
#   hybrid  embeddings + BM25 keyword search, max 3 chunks per lecture (option A, default: best
#           multi-hop coverage without extra cost)
#   rerank  option A + cross-encoder re-ranking (option B: +1.6 points multi-hop coverage, ~1.7 s more per question)
#   dense   embedding search only (the original tutor)
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower()


def max_distance_for(model_key: str | None = None) -> float:
    tuned = EMBEDDING_MODELS[model_key or EMBEDDING_KEY].get("max_distance")
    return tuned if tuned is not None else MAX_RETRIEVAL_DISTANCE


for _p in (DATA_RAW_DIR, DATA_PROCESSED_DIR):
    _p.mkdir(parents=True, exist_ok=True)
