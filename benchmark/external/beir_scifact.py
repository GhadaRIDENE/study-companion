"""
External retrieval check on BEIR SciFact (Hugging Face: BeIR/scifact, BeIR/scifact-qrels).

Embeds the 5,183 scientific abstracts and the 300 test claims with each model
(same prefixes as the tutor), ranks by cosine similarity in memory, and reports
nDCG@10, Recall@10, Recall@100 and MRR@10. Does not use Qdrant.

Run from the project root:
  python benchmark/external/beir_scifact.py                     # minilm and bge-small
  python benchmark/external/beir_scifact.py --models minilm e5-small
"""

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from config import EMBEDDING_MODELS  # noqa: E402
from knowledge_base.embed import embed_texts, get_model  # noqa: E402

CACHE = ROOT / "data" / "external" / "scifact"
RESULTS = ROOT / "benchmark" / "results" / "external"


def load_scifact():
    corpus = pd.read_parquet(hf_hub_download("BeIR/scifact", "corpus/corpus-00000-of-00001.parquet",
                                             repo_type="dataset", local_dir=CACHE))
    queries = pd.read_parquet(hf_hub_download("BeIR/scifact", "queries/queries-00000-of-00001.parquet",
                                              repo_type="dataset", local_dir=CACHE))
    qrels = pd.read_csv(hf_hub_download("BeIR/scifact-qrels", "test.tsv", repo_type="dataset",
                                        local_dir=CACHE), sep="\t", dtype=str)
    relevant = {}
    for row in qrels.itertuples(index=False):
        relevant.setdefault(row[0], {})[row[1]] = int(row[2])
    corpus["_id"] = corpus["_id"].astype(str)
    queries["_id"] = queries["_id"].astype(str)
    queries = queries[queries["_id"].isin(relevant)]
    docs = (corpus["title"].fillna("") + ". " + corpus["text"].fillna("")).tolist()
    return corpus["_id"].tolist(), docs, queries["_id"].tolist(), queries["text"].tolist(), relevant


def query_prefix(model_key: str) -> str:
    return EMBEDDING_MODELS[model_key]["query_prefix"]


def evaluate(model_key, doc_ids, docs, query_ids, query_texts, relevant):
    started = time.perf_counter()
    doc_vectors = np.asarray(embed_texts(docs, model_key), dtype=np.float32)
    index_seconds = time.perf_counter() - started
    model = get_model(model_key)
    started = time.perf_counter()
    query_vectors = model.encode([query_prefix(model_key) + text for text in query_texts],
                                 normalize_embeddings=True, show_progress_bar=False)
    query_seconds = time.perf_counter() - started

    ranking = np.argsort(-(query_vectors @ doc_vectors.T), axis=1)[:, :100]
    ndcg, recall10, recall100, mrr = [], [], [], []
    for qi, query_id in enumerate(query_ids):
        gains = relevant[query_id]
        ranked = [doc_ids[i] for i in ranking[qi]]
        dcg = sum(gains.get(doc, 0) / math.log2(rank + 2) for rank, doc in enumerate(ranked[:10]))
        ideal = sum(g / math.log2(rank + 2)
                    for rank, g in enumerate(sorted(gains.values(), reverse=True)[:10]))
        ndcg.append(dcg / ideal if ideal else 0.0)
        recall10.append(len(set(ranked[:10]) & set(gains)) / len(gains))
        recall100.append(len(set(ranked) & set(gains)) / len(gains))
        first = next((rank for rank, doc in enumerate(ranked[:10]) if doc in gains), None)
        mrr.append(1 / (first + 1) if first is not None else 0.0)
    mean = lambda values: round(float(np.mean(values)), 4)  # noqa: E731
    return {
        "model": EMBEDDING_MODELS[model_key]["name"],
        "ndcg@10": mean(ndcg), "recall@10": mean(recall10),
        "recall@100": mean(recall100), "mrr@10": mean(mrr),
        "corpus_embedding_seconds": round(index_seconds, 1),
        "query_embedding_seconds": round(query_seconds, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["minilm", "bge-small"], choices=sorted(EMBEDDING_MODELS))
    args = parser.parse_args()

    doc_ids, docs, query_ids, query_texts, relevant = load_scifact()
    print(f"SciFact: {len(docs)} documents, {len(query_ids)} test queries")
    results = {}
    for model_key in args.models:
        print(f"Embedding with {model_key} ...", flush=True)
        results[model_key] = evaluate(model_key, doc_ids, docs, query_ids, query_texts, relevant)

    print(f"\n{'model':12} {'nDCG@10':>8} {'R@10':>7} {'R@100':>7} {'MRR@10':>7} {'index s':>8}")
    for key, r in results.items():
        print(f"{key:12} {r['ndcg@10']:8.3f} {r['recall@10']:7.3f} {r['recall@100']:7.3f} "
              f"{r['mrr@10']:7.3f} {r['corpus_embedding_seconds']:8.0f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"scifact_{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"dataset": "BeIR/scifact test", "documents": len(docs),
                               "queries": len(query_ids), "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
