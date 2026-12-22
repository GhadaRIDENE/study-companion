"""
Multi-hop retrieval experiment: compares search strategies on the frozen eval index.

Strategies (all return the top-k chunks for a question):
  dense      embedding search only (what the tutor does today)
  diverse    dense, but at most CAP chunks from the same lecture file in the top-k
  hybrid     dense + keyword search (BM25), merged with reciprocal rank fusion
  hybrid+div hybrid, then the same per-lecture cap
  decompose  the LLM splits the question into sub-questions; each is searched
             (hybrid) and the results are interleaved, then the per-lecture cap
             (only with --decompose; sub-questions are cached)

Every strategy is applied to every in-scope question, because the tutor cannot know
in advance which questions span several lectures. Reported:
  multi-hop: source coverage@4 (what the tutor reads), @5, @10, for the old 15, new 15, all
  single-source: Recall@1, Recall@5, MRR (to check nothing gets worse)

The collection is copied once to benchmark/results/cache/ so every run uses the same data.

Run from the project root:
  python benchmark/multihop_experiment.py --embedding bge-small
  python benchmark/multihop_experiment.py --embedding bge-small --decompose
"""

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from benchmark.run_eval import _filename, _matching_sources  # noqa: E402
from knowledge_base.embed import embed_query  # noqa: E402

BENCHMARK = ROOT / "benchmark" / "course_questions.jsonl"
CACHE = ROOT / "benchmark" / "results" / "cache"
RESULTS = ROOT / "benchmark" / "results" / "multihop"
OLD_MULTI_HOP = {f"MH-{i:02d}" for i in range(1, 16)}
KS = (1, 4, 5, 10)
POOL = 30      # candidates considered before re-ranking
CAP = 2        # max chunks per lecture file in the top-k (diversity); --cap overrides
RRF_K = 60     # standard reciprocal-rank-fusion constant
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # small cross-encoder (~90 MB), CPU friendly

# tokens/BM25 (with the minus-sign normalisation for "N-1") are shared with the app
from knowledge_base.hybrid import BM25, tokens  # noqa: E402,F401


# ---------- data ----------

def load_chunks(collection: str) -> list[dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{collection}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from knowledge_base.vector_store import get_client
    client, chunks, offset = get_client(), [], None
    while True:
        points, offset = client.scroll(collection_name=collection, offset=offset, limit=256,
                                       with_payload=True, with_vectors=True)
        for point in points:
            payload = point.payload or {}
            chunks.append({"id": str(point.id), "document": payload.get("document", ""),
                           "metadata": payload.get("metadata", {}), "vector": list(point.vector)})
        if offset is None:
            break
    path.write_text(json.dumps(chunks), encoding="utf-8")
    return chunks


# ---------- strategies ----------

class Searcher:
    def __init__(self, chunks: list[dict], model_key: str):
        self.chunks = chunks
        self.model_key = model_key
        self.matrix = np.asarray([chunk["vector"] for chunk in chunks], dtype=np.float32)
        self.matrix /= np.linalg.norm(self.matrix, axis=1, keepdims=True)
        self.bm25 = BM25([chunk["document"] for chunk in chunks])
        self.files = [_filename(str(chunk["metadata"].get("source_path", ""))) for chunk in chunks]
        self._query_cache: dict[str, np.ndarray] = {}

    def dense_rank(self, query: str) -> list[int]:
        if query not in self._query_cache:
            self._query_cache[query] = np.asarray(embed_query(query, self.model_key), dtype=np.float32)
        return list(np.argsort(-(self.matrix @ self._query_cache[query])))

    def keyword_rank(self, query: str) -> list[int]:
        scores = self.bm25.scores(query)
        return [i for i in np.argsort(-scores) if scores[i] > 0]

    def hybrid_rank(self, query: str) -> list[int]:
        fused = defaultdict(float)
        for ranking in (self.dense_rank(query)[:POOL], self.keyword_rank(query)[:POOL]):
            for rank, index in enumerate(ranking):
                fused[index] += 1 / (RRF_K + rank + 1)
        return sorted(fused, key=fused.get, reverse=True)

    def cap_per_file(self, ranking: list[int], k: int) -> list[int]:
        picked, skipped, per_file = [], [], Counter()
        for index in ranking[:POOL]:
            if per_file[self.files[index]] < CAP:
                picked.append(index)
                per_file[self.files[index]] += 1
            else:
                skipped.append(index)
            if len(picked) == k:
                break
        return (picked + skipped)[:k]

    def interleave(self, rankings: list[list[int]]) -> list[int]:
        merged, seen = [], set()
        for row in zip(*[r[:POOL] for r in rankings]):
            for index in row:
                if index not in seen:
                    seen.add(index)
                    merged.append(index)
        return merged

    def run(self, strategy: str, question: str, k: int, subqueries: list[str] | None = None) -> list[int]:
        if strategy == "dense":
            return self.dense_rank(question)[:k]
        if strategy == "diverse":
            return self.cap_per_file(self.dense_rank(question), k)
        if strategy == "hybrid":
            return self.hybrid_rank(question)[:k]
        if strategy == "hybrid+div":
            return self.cap_per_file(self.hybrid_rank(question), k)
        if strategy == "decompose":
            queries = [question] + (subqueries or [])
            return self.cap_per_file(self.interleave([self.hybrid_rank(q) for q in queries]), k)
        if strategy == "rerank":
            return self.rerank(question, self.hybrid_rank(question))[:k]
        if strategy == "rerank+div":
            return self.cap_per_file(self.rerank(question, self.hybrid_rank(question)), k)
        raise ValueError(strategy)

    def rerank(self, question: str, ranking: list[int]) -> list[int]:
        """Re-score the POOL hybrid candidates with a cross-encoder (reads question and chunk together)."""
        if not hasattr(self, "_reranker"):
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(RERANKER)
            self._rerank_cache = {}
        if question not in self._rerank_cache:
            candidates = ranking[:POOL]
            scores = self._reranker.predict([(question, self.chunks[i]["document"]) for i in candidates])
            self._rerank_cache[question] = [candidates[i] for i in np.argsort(-np.asarray(scores))]
        return self._rerank_cache[question]


# ---------- LLM question splitting ----------

def decompose(question: str, llm_model: str | None) -> list[str]:
    from agents.tutor import _ollama_generate
    schema = {"type": "object", "properties": {"subquestions": {"type": "array", "items": {"type": "string"}}},
              "required": ["subquestions"]}
    prompt = ("Split the student's question into 1 to 3 short, self-contained search queries, one per "
              "distinct topic or method it asks about. If it asks about a single thing, return it unchanged "
              "as the only query. Return JSON only.\n\nQuestion: " + question)
    try:
        result = json.loads(_ollama_generate(prompt, max_tokens=150, response_format=schema, llm_model=llm_model))
        return [q.strip() for q in result.get("subquestions", []) if isinstance(q, str) and q.strip()][:3]
    except (ValueError, OSError):
        return []


# ---------- evaluation ----------

def evaluate(searcher: Searcher, items: list[dict], strategy: str, subq: dict) -> dict:
    single, multi = defaultdict(list), defaultdict(list)
    for item in items:
        gold = item["gold_sources"]
        ranking = searcher.run(strategy, item["question"], max(KS), subq.get(item["id"]))
        hits = [{"metadata": searcher.chunks[i]["metadata"]} for i in ranking]
        if item["type"] == "multi_hop":
            group = "old" if item["id"] in OLD_MULTI_HOP else "new"
            for k in KS:
                covered = {s for hit in hits[:k] for s in _matching_sources(hit, gold)}
                value = len(covered) / len(gold)
                multi[(group, k)].append(value)
                multi[("all", k)].append(value)
        else:
            first = next((rank for rank, hit in enumerate(hits, 1) if _matching_sources(hit, gold)), None)
            single["R@1"].append(first == 1)
            single["R@5"].append(first is not None and first <= 5)
            single["MRR"].append(1 / first if first else 0.0)
    mean = lambda values: round(float(np.mean(values)), 4)  # noqa: E731
    return {
        "single": {name: mean(values) for name, values in single.items()} | {"n": len(single["R@1"])},
        "multi_hop": {f"{group}@{k}": mean(values) for (group, k), values in multi.items()}
                     | {"n_old": len(multi[("old", 1)]), "n_new": len(multi[("new", 1)])},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embedding", default="bge-small")
    parser.add_argument("--decompose", action="store_true", help="also test LLM question splitting")
    parser.add_argument("--llm", default=None)
    parser.add_argument("--rerank", action="store_true", help="also test a cross-encoder reranker")
    parser.add_argument("--cap", type=int, default=CAP, help="max chunks per lecture file in the top-k")
    args = parser.parse_args()
    globals()["CAP"] = args.cap

    collection = f"eval__{args.embedding}"
    items = [json.loads(line) for line in BENCHMARK.read_text(encoding="utf-8").splitlines() if line.strip()]
    items = [item for item in items if item["category"] == "in_scope" and item["gold_sources"]]
    searcher = Searcher(load_chunks(collection), args.embedding)
    print(f"{collection}: {len(searcher.chunks)} chunks, {len(items)} in-scope questions")

    strategies = ["dense", "diverse", "hybrid", "hybrid+div"] + (["rerank", "rerank+div"] if args.rerank else [])
    subq = {}
    if args.decompose:
        path = CACHE / f"subquestions_{(args.llm or 'default').replace(':', '-')}.json"
        subq = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        todo = [item for item in items if item["id"] not in subq]
        for count, item in enumerate(todo, 1):
            subq[item["id"]] = decompose(item["question"], args.llm)
            print(f"\r[split] {count}/{len(todo)}", end="", flush=True)
            if count % 10 == 0 or count == len(todo):
                path.write_text(json.dumps(subq, indent=1), encoding="utf-8")
        print()
        strategies.append("decompose")

    results = {strategy: evaluate(searcher, items, strategy, subq) for strategy in strategies}
    pct = lambda value: f"{100 * value:5.1f}"  # noqa: E731
    print(f"\n{'strategy':11} | multi-hop cov@4  old  new  all | cov@5 all | cov@10 all | single R@1  R@5   MRR")
    for strategy, r in results.items():
        m, s = r["multi_hop"], r["single"]
        print(f"{strategy:11} |              {pct(m['old@4'])} {pct(m['new@4'])} {pct(m['all@4'])} |"
              f"   {pct(m['all@5'])} |    {pct(m['all@10'])} |   {pct(s['R@1'])} {pct(s['R@5'])} {s['MRR']:.3f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{args.embedding}_{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"collection": collection, "chunks": len(searcher.chunks), "pool": POOL,
                               "cap_per_file": CAP, "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
