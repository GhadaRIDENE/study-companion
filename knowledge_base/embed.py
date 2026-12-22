"""
Local embedding model wrapper. Downloads once (from Hugging Face) then
runs fully offline/local -- no per-request API calls, matching your
"local models" choice.

Every function takes an optional model_key (see EMBEDDING_MODELS in config);
None means the app's configured model.
"""

from config import EMBEDDING_KEY, EMBEDDING_MODELS

_models = {}


def get_model(model_key: str | None = None):
    key = model_key or EMBEDDING_KEY
    if key not in _models:
        # imported lazily so the rest of the app doesn't need torch installed
        # just to import this module
        from sentence_transformers import SentenceTransformer
        _models[key] = SentenceTransformer(EMBEDDING_MODELS[key]["name"])
    return _models[key]


def _encode(texts: list[str], model_key: str | None) -> list[list[float]]:
    """L2-normalized vectors, so cosine similarity == dot product,
    matching the Qdrant cosine collection."""
    if not texts:
        return []
    embeddings = get_model(model_key).encode(
        texts, show_progress_bar=False, normalize_embeddings=True
    )
    return embeddings.tolist()


def embed_texts(texts: list[str], model_key: str | None = None) -> list[list[float]]:
    """Batch-embed passages (chunks) for indexing."""
    prefix = EMBEDDING_MODELS[model_key or EMBEDDING_KEY]["passage_prefix"]
    return _encode([prefix + text for text in texts], model_key)


def embed_query(query: str, model_key: str | None = None) -> list[float]:
    prefix = EMBEDDING_MODELS[model_key or EMBEDDING_KEY]["query_prefix"]
    return _encode([prefix + query], model_key)[0]
