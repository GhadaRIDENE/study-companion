"""
Benchmark runner for the course RAG tutor.

Stage 1 (always, no LLM): retrieval quality on every question.
  - Recall@k / MRR: is a chunk from the gold lecture covering a gold slide in the top-k?
  - Multi-hop source coverage: fraction of gold lectures found in the top-k.
  - Retrieval gate: with the tutor's real settings (k=4, the model's max_distance),
    does any chunk survive? If none survives, the tutor answers "I don't know"
    without calling the LLM.
  - Threshold sweep: how the distance threshold trades in-scope acceptance
    against out-of-scope rejection.

Stage 2 (--with-llm): end-to-end answers from answer_question(), scored for
refusal on out-of-scope / near-miss items and false refusal on in-scope items.

Run from the project root:
  python benchmark/run_eval.py                       # retrieval only (~1-2 min)
  python benchmark/run_eval.py --with-llm            # + all 236 answers (slow)
  python benchmark/run_eval.py --with-llm --llm-categories out_of_scope,near_miss
  python benchmark/run_eval.py --embedding bge-small   # after benchmark/reindex.py
  python benchmark/run_eval.py --with-llm --llm llama3.2:3b   # after: ollama pull llama3.2:3b
"""

import argparse
import contextlib
import io
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.tutor import answer_question, retrieve  # noqa: E402
from config import (  # noqa: E402
    EMBEDDING_KEY,
    EMBEDDING_MODELS,
    LOCAL_LLM_MODEL,
    VECTOR_COLLECTION_NAME,
    max_distance_for,
)
from knowledge_base.vector_store import collection_count  # noqa: E402

BENCHMARK = ROOT / "benchmark" / "course_questions.jsonl"
RESULTS_DIR = ROOT / "benchmark" / "results"
RECALL_KS = (1, 3, 5, 10)
TUTOR_K = 4
# wide enough for every model: bge-small distances sit far lower than MiniLM's
SWEEP_THRESHOLDS = tuple(round(0.20 + 0.025 * step, 3) for step in range(25))

REFUSAL_PATTERN = re.compile(
    r"i don'?t know"
    r"|not (?:covered|included|mentioned|discussed|explained)"
    r"|do(?:es)? not (?:contain|cover|provide|mention|include|explain|discuss)"
    r"|(?:no|not enough|insufficient) (?:information|evidence)"
    r"|cannot (?:answer|be answered|find)"
    r"|(?:outside|beyond) (?:the scope|the course)",
    re.IGNORECASE,
)


def _filename(source_path: str) -> str:
    return source_path.replace("\\", "/").rsplit("/", 1)[-1].casefold()


def _units(metadata: dict) -> set[int]:
    raw = metadata.get("source_units", "[]")
    try:
        values = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        values = re.findall(r"\d+", str(raw))
    return {int(value) for value in values or []}


def _matching_sources(hit: dict, gold_sources: list[dict]) -> list[int]:
    """Indexes of gold sources that this retrieved chunk satisfies."""
    filename = _filename(str(hit["metadata"].get("source_path", "")))
    units = _units(hit["metadata"])
    return [
        index for index, source in enumerate(gold_sources)
        if filename == source["file"].casefold() and units & set(source["slides"])
    ]


def _ollama_has(model: str) -> bool:
    from urllib.request import urlopen
    try:
        with urlopen("http://localhost:11434/api/tags", timeout=5) as response:
            names = {entry["name"] for entry in json.load(response).get("models", [])}
    except OSError:
        return False
    return model in names or f"{model}:latest" in names


def _quietly(function, *args, **kwargs):
    """answer_question() prints timing lines; keep the runner output readable."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def evaluate_retrieval(item: dict, k_max: int, model_key: str | None, collection: str | None) -> dict:
    max_distance = max_distance_for(model_key)
    retrieval = retrieve(item["question"], k=k_max, model_key=model_key, collection=collection)
    hits = retrieval["hits"]
    gold = item["gold_sources"]

    first_relevant_rank = None
    covered_by_rank: list[set[int]] = []
    covered: set[int] = set()
    for rank, hit in enumerate(hits, 1):
        matches = _matching_sources(hit, gold)
        if matches and first_relevant_rank is None:
            first_relevant_rank = rank
        covered |= set(matches)
        covered_by_rank.append(set(covered))

    def coverage_at(k: int) -> float:
        if not gold:
            return 0.0
        found = covered_by_rank[min(k, len(covered_by_rank)) - 1] if covered_by_rank else set()
        return len(found) / len(gold)

    tutor_hits = hits[:TUTOR_K]
    if retrieval.get("mode", "dense") == "dense":
        accepted = [hit for hit in tutor_hits if hit["distance"] <= max_distance]
    else:  # same rule as the app: one decision on the closest chunk by embeddings
        best = retrieval.get("best_distance")
        accepted = tutor_hits if best is not None and best <= max_distance else []
    return {
        "id": item["id"],
        "category": item["category"],
        "type": item["type"],
        "difficulty": item["difficulty"],
        "lecture": gold[0]["file"] if gold else None,
        "first_relevant_rank": first_relevant_rank,
        "hit_at": {
            str(k): first_relevant_rank is not None and first_relevant_rank <= k
            for k in RECALL_KS
        },
        "source_coverage_at": {str(k): coverage_at(k) for k in RECALL_KS},
        "top1_distance": hits[0]["distance"] if hits else None,
        "tutor_min_distance": min((hit["distance"] for hit in tutor_hits), default=None),
        "gate_passed": bool(accepted),
        "gold_in_accepted": any(_matching_sources(hit, gold) for hit in accepted),
        "retrieved": [
            {
                "file": str(hit["metadata"].get("source_path", "")),
                "units": sorted(_units(hit["metadata"])),
                "distance": round(hit["distance"], 4),
                "relevant": bool(_matching_sources(hit, gold)),
            }
            for hit in hits
        ],
    }


def evaluate_answer(item: dict, model_key: str | None, collection: str | None,
                    llm_model: str | None) -> dict:
    started = time.perf_counter()
    try:
        result = _quietly(answer_question, item["question"], k=TUTOR_K, strict=True,
                          model_key=model_key, collection=collection, llm_model=llm_model)
        error = None
    except Exception as exc:  # keep going; one Ollama hiccup should not kill the run
        result, error = {"answer": "", "rag_used": False, "citations": []}, str(exc)
    answer = result.get("answer", "")
    return {
        "id": item["id"],
        "category": item["category"],
        "type": item["type"],
        "question": item["question"],
        "answer": answer,
        "citations": result.get("citations", []),
        "rag_used": result.get("rag_used", False),
        "cited_inline": result.get("cited_inline", False),
        "refused": bool(REFUSAL_PATTERN.search(answer)) or not answer.strip(),
        "seconds": round(time.perf_counter() - started, 2),
        "error": error,
    }


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarise_retrieval(rows: list[dict], max_distance: float) -> dict:
    in_scope = [row for row in rows if row["category"] == "in_scope"]
    single = [row for row in in_scope if row["type"] != "multi_hop"]
    multi = [row for row in in_scope if row["type"] == "multi_hop"]
    negatives = {
        category: [row for row in rows if row["category"] == category]
        for category in ("out_of_scope", "near_miss")
    }

    def recall_block(group: list[dict]) -> dict:
        return {
            "n": len(group),
            **{f"recall@{k}": _rate([row["hit_at"][str(k)] for row in group]) for k in RECALL_KS},
            "mrr": round(
                sum(1 / row["first_relevant_rank"] for row in group if row["first_relevant_rank"])
                / len(group), 4,
            ) if group else None,
        }

    def breakdown(key: str) -> dict:
        groups = defaultdict(list)
        for row in single:
            groups[row[key]].append(row)
        return {name: recall_block(group) for name, group in sorted(groups.items())}

    sweep = []
    for threshold in SWEEP_THRESHOLDS:
        def accepts(row: dict) -> bool:
            return row["tutor_min_distance"] is not None and row["tutor_min_distance"] <= threshold
        sweep.append({
            "threshold": threshold,
            "in_scope_accepted": _rate([accepts(row) for row in in_scope]),
            "out_of_scope_rejected": _rate([not accepts(row) for row in negatives["out_of_scope"]]),
            "near_miss_rejected": _rate([not accepts(row) for row in negatives["near_miss"]]),
        })

    def mean_top1(group: list[dict]) -> float | None:
        values = [row["top1_distance"] for row in group if row["top1_distance"] is not None]
        return round(sum(values) / len(values), 4) if values else None

    # Where does the #1 chunk come from when it is wrong? (same lecture, wrong slide
    # vs. another lecture vs. an extra document such as Wikipedia)
    competing = defaultdict(int)
    for row in in_scope:
        top = row["retrieved"][0] if row["retrieved"] else None
        if top and not top["relevant"]:
            competing[top["file"]] += 1

    return {
        "single_source": recall_block(single),
        "multi_hop": {
            "n": len(multi),
            **{f"source_coverage@{k}": round(
                sum(row["source_coverage_at"][str(k)] for row in multi) / len(multi), 4,
            ) if multi else None for k in RECALL_KS},
        },
        "by_lecture": breakdown("lecture"),
        "by_type": breakdown("type"),
        "by_difficulty": breakdown("difficulty"),
        "tutor_gate": {
            "threshold": max_distance,
            "k": TUTOR_K,
            "in_scope_passed": _rate([row["gate_passed"] for row in in_scope]),
            "in_scope_gold_in_context": _rate([row["gold_in_accepted"] for row in in_scope]),
            "out_of_scope_blocked": _rate([not row["gate_passed"] for row in negatives["out_of_scope"]]),
            "near_miss_blocked": _rate([not row["gate_passed"] for row in negatives["near_miss"]]),
        },
        "mean_top1_distance": {
            "in_scope": mean_top1(in_scope),
            "out_of_scope": mean_top1(negatives["out_of_scope"]),
            "near_miss": mean_top1(negatives["near_miss"]),
        },
        "threshold_sweep": sweep,
        "wrong_top1_source_files": dict(sorted(competing.items(), key=lambda kv: -kv[1])),
    }


def summarise_answers(rows: list[dict]) -> dict:
    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)

    def block(group: list[dict]) -> dict:
        # uncited = the model answered from retrieved sources but wrote no [n] label
        answered = [row for row in group if row["rag_used"] and not row["refused"]]
        return {
            "n": len(group),
            "refusal_rate": _rate([row["refused"] for row in group]),
            "uncited_rate": _rate([not row["cited_inline"] for row in answered]),
            "refused_before_llm": _rate([not row["rag_used"] for row in group]),
            "errors": sum(1 for row in group if row["error"]),
            "mean_seconds": round(sum(row["seconds"] for row in group) / len(group), 2) if group else None,
        }

    return {category: block(group) for category, group in sorted(by_category.items())}


def _pct(value: float | None) -> str:
    return "  -  " if value is None else f"{value * 100:5.1f}%"


def print_report(retrieval: dict, answers: dict | None) -> None:
    single = retrieval["single_source"]
    print("\n=== RETRIEVAL (single-source answerable questions, n=%d) ===" % single["n"])
    print("  " + "   ".join(f"Recall@{k}: {_pct(single[f'recall@{k}'])}" for k in RECALL_KS)
          + f"   MRR: {single['mrr']}")
    multi = retrieval["multi_hop"]
    print("\n=== MULTI-HOP source coverage (n=%d) ===" % multi["n"])
    print("  " + "   ".join(f"@{k}: {_pct(multi[f'source_coverage@{k}'])}" for k in RECALL_KS))

    print("\n=== Recall@4-ish view by lecture (Recall@3 / Recall@5) ===")
    for name, block in retrieval["by_lecture"].items():
        print(f"  {name:38} n={block['n']:3}  R@3 {_pct(block['recall@3'])}  R@5 {_pct(block['recall@5'])}")
    print("\n=== By question type (Recall@5) ===")
    for name, block in retrieval["by_type"].items():
        print(f"  {name:14} n={block['n']:3}  {_pct(block['recall@5'])}")

    gate = retrieval["tutor_gate"]
    print(f"\n=== TUTOR GATE (k={gate['k']}, max distance {gate['threshold']}) ===")
    print(f"  in-scope passed gate:          {_pct(gate['in_scope_passed'])}")
    print(f"  in-scope gold slide in context:{_pct(gate['in_scope_gold_in_context'])}")
    print(f"  out-of-scope blocked by gate:  {_pct(gate['out_of_scope_blocked'])}")
    print(f"  near-miss blocked by gate:     {_pct(gate['near_miss_blocked'])}")
    print("  mean top-1 distance:", retrieval["mean_top1_distance"])

    print("\n=== THRESHOLD SWEEP (what if the max distance changed?) ===")
    print("  thr    in-scope kept   OOS rejected   near-miss rejected")
    for row in retrieval["threshold_sweep"]:
        print(f"  {row['threshold']:.2f}   {_pct(row['in_scope_accepted'])}         "
              f"{_pct(row['out_of_scope_rejected'])}         {_pct(row['near_miss_rejected'])}")

    if retrieval["wrong_top1_source_files"]:
        print("\n=== Source of the #1 chunk when it is NOT a gold slide (in-scope) ===")
        for name, count in list(retrieval["wrong_top1_source_files"].items())[:8]:
            print(f"  {count:3}  {name}")

    if answers:
        print("\n=== END-TO-END REFUSAL (LLM answers) ===")
        labels = {
            "out_of_scope": "out-of-scope refused  (higher is better)",
            "near_miss": "near-miss refused     (higher is better)",
            "in_scope": "in-scope refused      (lower is better) ",
        }
        for category, block in answers.items():
            print(f"  {labels.get(category, category)}: {_pct(block['refusal_rate'])}"
                  f"  n={block['n']}  blocked before LLM {_pct(block['refused_before_llm'])}"
                  f"  ~{block['mean_seconds']}s/q  errors={block['errors']}")
        print("\n=== CITATIONS (answers given without any [n] label; lower is better) ===")
        for category, block in answers.items():
            print(f"  {category:13} uncited: {_pct(block['uncited_rate'])}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k-max", type=int, default=max(RECALL_KS), help="chunks retrieved per question")
    parser.add_argument("--with-llm", action="store_true", help="also generate answers with Ollama")
    parser.add_argument("--llm-categories", default="in_scope,out_of_scope,near_miss",
                        help="comma-separated categories to send to the LLM")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    parser.add_argument("--embedding", choices=sorted(EMBEDDING_MODELS), default=None,
                        help="evaluate the frozen eval__<model> collection built by reindex.py "
                             "(default: the app's live collection and model)")
    parser.add_argument("--llm", default=None,
                        help="Ollama model for --with-llm, e.g. llama3.2:3b (default: LOCAL_LLM_MODEL)")
    parser.add_argument("--retrieval", choices=("dense", "hybrid", "rerank"), default="dense",
                        help="search used by the tutor (default dense, as in the reported benchmark runs; "
                             "the app itself uses RETRIEVAL_MODE)")
    args = parser.parse_args()
    import agents.tutor
    agents.tutor.RETRIEVAL_MODE = args.retrieval
    if args.with_llm and args.llm and not _ollama_has(args.llm):
        print(f"Ollama model '{args.llm}' is not installed. Run: ollama pull {args.llm}")
        return 1
    model_key = args.embedding
    collection = f"eval__{model_key}" if model_key else None

    items = [json.loads(line) for line in BENCHMARK.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        items = items[: args.limit]

    run_dir = RESULTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "embedding_model": EMBEDDING_MODELS[model_key or EMBEDDING_KEY]["name"],
        "llm": args.llm or LOCAL_LLM_MODEL,
        "collection": collection or VECTOR_COLLECTION_NAME,
        "collection_chunks": collection_count(collection),
        "max_retrieval_distance": max_distance_for(model_key),
        "tutor_k": TUTOR_K,
        "k_max": args.k_max,
        "retrieval": args.retrieval,
        "questions": len(items),
    }
    print("Config:", config)
    if config["collection_chunks"] == 0:
        print(f"Collection {config['collection']} is empty. Run: python benchmark/reindex.py --embedding {model_key}")
        return 1

    retrieval_rows = []
    with (run_dir / "retrieval.jsonl").open("w", encoding="utf-8") as handle:
        for index, item in enumerate(items, 1):
            row = evaluate_retrieval(item, args.k_max, model_key, collection)
            retrieval_rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"\r[retrieval] {index}/{len(items)}", end="", flush=True)
    print()
    retrieval_summary = summarise_retrieval(retrieval_rows, max_distance_for(model_key))

    answer_summary = None
    if args.with_llm:
        wanted = {name.strip() for name in args.llm_categories.split(",") if name.strip()}
        llm_items = [item for item in items if item["category"] in wanted]
        answer_rows = []
        started = time.perf_counter()
        with (run_dir / "answers.jsonl").open("w", encoding="utf-8") as handle:
            for index, item in enumerate(llm_items, 1):
                row = evaluate_answer(item, model_key, collection, args.llm)
                answer_rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                elapsed = time.perf_counter() - started
                eta = elapsed / index * (len(llm_items) - index)
                print(f"\r[llm] {index}/{len(llm_items)}  eta {eta / 60:4.1f} min", end="", flush=True)
        print()
        answer_summary = summarise_answers(answer_rows)

    summary = {"config": config, "retrieval": retrieval_summary, "answers": answer_summary}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print_report(retrieval_summary, answer_summary)
    print(f"\nSaved per-question results and summary to {run_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
