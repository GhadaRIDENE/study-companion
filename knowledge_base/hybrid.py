"""Hybrid search shared by the app (agents/tutor.retrieve) and the benchmark (benchmark/multihop_experiment.py).

  dense   embedding search only
  hybrid  embedding search + keyword search (BM25), merged with reciprocal rank fusion,
          then at most CAP chunks from the same lecture file in the top-k          (option A)
  rerank  hybrid candidates re-ordered by a cross-encoder, then the same cap        (option B)

Keyword search normalises minus signs first: the slides write "N −1" / "N−1" (Unicode minus,
sometimes with a space) while students type "N-1"; without this the two never match.
"""

import math
import re
from collections import Counter, defaultdict

import numpy as np

POOL = 30      # candidates considered before the cap / re-ranking
CAP = 3        # max chunks per lecture file in the top-k
RRF_K = 60     # standard reciprocal-rank-fusion constant
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

STOP = set("""a an the of and or to in is are was were be been for on with as by at from that this these those
it its which what how why when where who whom do does did can could should would will into than then there their
they them we our you your he she his her not no but if so such each both between about across course lecture
lectures explain describe described different used use using also more most other some any all one two""".split())

_DASHES = re.compile(r"[−‐‑‒–—―]")   # minus sign, hyphens, en/em dashes
_SPACED_MINUS = re.compile(r"\b([a-z0-9]+)\s*-\s*([0-9]+)\b")           # "n - 1", "n -1" -> "n-1"


def normalise(text: str) -> str:
    text = _DASHES.sub("-", text.casefold())
    return _SPACED_MINUS.sub(r"\1-\2", text)


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalise(text))
    out = []
    for word in words:
        if word in STOP:
            continue
        out.append(word[:-1] if len(word) > 4 and word.endswith("s") else word)  # crude plural strip
    return out


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(tokens(doc)) for doc in documents]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.avg = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        df = Counter(term for doc in self.docs for term in doc)
        n = len(self.docs)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> np.ndarray:
        result = np.zeros(len(self.docs))
        for term in set(tokens(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, doc in enumerate(self.docs):
                tf = doc.get(term)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                    result[i] += idf * tf * (self.k1 + 1) / norm
        return result


def lecture_file(metadata: dict) -> str:
    return str(metadata.get("source_path", "")).replace("\\", "/").rsplit("/", 1)[-1].casefold()


_reranker = None


def _cross_encoder():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANKER)
    return _reranker


class HybridIndex:
    """In-memory copy of a collection: normalised vectors, BM25 index, lecture file per chunk."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.matrix = np.asarray([chunk["vector"] for chunk in chunks], dtype=np.float32)
        self.matrix /= np.linalg.norm(self.matrix, axis=1, keepdims=True)
        self.bm25 = BM25([chunk["document"] for chunk in chunks])
        self.files = [lecture_file(chunk["metadata"]) for chunk in chunks]

    def similarities(self, query_vector) -> np.ndarray:
        vector = np.asarray(query_vector, dtype=np.float32)
        return self.matrix @ (vector / np.linalg.norm(vector))

    def dense_rank(self, sims: np.ndarray, allowed: np.ndarray) -> list[int]:
        return [int(i) for i in np.argsort(-sims) if allowed[i]]

    def keyword_rank(self, query: str, allowed: np.ndarray) -> list[int]:
        scores = self.bm25.scores(query)
        return [int(i) for i in np.argsort(-scores) if scores[i] > 0 and allowed[i]]

    def hybrid_rank(self, query: str, sims: np.ndarray, allowed: np.ndarray) -> list[int]:
        fused = defaultdict(float)
        for ranking in (self.dense_rank(sims, allowed)[:POOL], self.keyword_rank(query, allowed)[:POOL]):
            for rank, index in enumerate(ranking):
                fused[index] += 1 / (RRF_K + rank + 1)
        return sorted(fused, key=fused.get, reverse=True)

    def rerank(self, query: str, ranking: list[int]) -> list[int]:
        candidates = ranking[:POOL]
        if not candidates:
            return []
        scores = _cross_encoder().predict([(query, self.chunks[i]["document"]) for i in candidates])
        return [candidates[i] for i in np.argsort(-np.asarray(scores))]

    def cap_per_file(self, ranking: list[int], k: int, cap: int = CAP) -> list[int]:
        picked, skipped, per_file = [], [], Counter()
        for index in ranking[:POOL]:
            if per_file[self.files[index]] < cap:
                picked.append(index)
                per_file[self.files[index]] += 1
            else:
                skipped.append(index)
            if len(picked) == k:
                break
        return (picked + skipped)[:k]

    def search(self, query: str, query_vector, k: int, mode: str = "hybrid",
               doc_types: tuple[str, ...] | None = None) -> list[tuple[int, float]]:
        """Return [(chunk index, cosine distance)] for the top-k chunks under the chosen mode."""
        sims = self.similarities(query_vector)
        allowed = np.array([doc_types is None or chunk["metadata"].get("doc_type") in doc_types
                            for chunk in self.chunks])
        if mode == "dense":
            ranking = self.dense_rank(sims, allowed)[:k]
        elif mode == "hybrid":
            ranking = self.cap_per_file(self.hybrid_rank(query, sims, allowed), k)
        elif mode == "rerank":
            ranking = self.cap_per_file(self.rerank(query, self.hybrid_rank(query, sims, allowed)), k)
        else:
            raise ValueError(f"unknown retrieval mode: {mode}")
        return [(i, float(1.0 - sims[i])) for i in ranking]
