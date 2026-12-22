"""
Grader validation on the Mohler short-answer dataset (Hugging Face: nkazi/MohlerASAG).

Each student answer is graded with the tutor's own grader (grade_with_evidence,
same prompt as the exam page) using the instructor's reference answer as evidence.
Scores are compared with the average of the two human graders (0-5 scale):
Spearman and Pearson correlation, quadratic weighted kappa (QWK) and MAE.

Uses only the local Ollama model (no Qdrant). Progress is saved after every answer
and an interrupted run resumes where it stopped.

Run from the project root:
  python benchmark/external/mohler_grader.py --sample 5            # smoke test
  python benchmark/external/mohler_grader.py --sample 300          # ~1.5-3 h
  python benchmark/external/mohler_grader.py --sample 300 --llm llama3.2:3b
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402,F401  (certificate fix + .env)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

from agents.tutor import grade_with_evidence  # noqa: E402
from config import LOCAL_LLM_MODEL  # noqa: E402

CACHE = ROOT / "data" / "external" / "mohler"
RESULTS = ROOT / "benchmark" / "results" / "external"


def load_mohler() -> pd.DataFrame:
    path = hf_hub_download("nkazi/MohlerASAG", "data/cleaned-oe-00001.parquet",
                           repo_type="dataset", local_dir=CACHE)
    df = pd.read_parquet(path)
    for column in ("question", "instructor_answer", "student_answer"):
        df[column] = df[column].str.replace("<STOP>", " ", regex=False).str.split().str.join(" ")
    df["human"] = df["score_avg"].astype(float)
    return df


def sample_answers(df: pd.DataFrame, size: int | None, seed: int) -> pd.DataFrame:
    """Spread the sample evenly over the 80 questions so no question dominates."""
    if size is None or size >= len(df):
        return df
    per_question = max(1, size // df["question"].nunique())
    picked = df.sample(frac=1, random_state=seed).groupby("question").head(per_question)
    if len(picked) < size:
        rest = df.drop(picked.index).sample(size - len(picked), random_state=seed)
        picked = pd.concat([picked, rest])
    return picked.sample(frac=1, random_state=seed).head(size)


def metrics(rows: list[dict]) -> dict:
    graded = [row for row in rows if row["score"] is not None]
    if len(graded) < 2:
        return {"graded": len(graded), "failed": len(rows) - len(graded)}
    human =np.array([row["human"] for row in graded])
    machine = np.array([row["score"] * 5 for row in graded])         # 0..1 -> 0..5
    human_levels = np.rint(human / 5 * 4).astype(int)                 # 0..5 -> 5 levels
    machine_levels = np.rint(machine / 5 * 4).astype(int)
    return {
        "graded": len(graded),
        "failed": len(rows) - len(graded),
        "spearman": round(float(spearmanr(human, machine).statistic), 3),
        "pearson": round(float(pearsonr(human, machine).statistic), 3),
        "qwk": round(float(cohen_kappa_score(human_levels, machine_levels, weights="quadratic")), 3),
        "mae": round(float(np.mean(np.abs(human - machine))), 3),
        "mae_constant_baseline": round(float(np.mean(np.abs(human - human.mean()))), 3),
        "mean_human": round(float(human.mean()), 2),
        "mean_grader": round(float(machine.mean()), 2),
        "median_seconds": round(float(np.median([row["seconds"] for row in graded])), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=int, default=300, help="number of answers (default 300)")
    parser.add_argument("--all", action="store_true", help="grade all 2,273 answers")
    parser.add_argument("--llm", default=None, help="Ollama model (default: LOCAL_LLM_MODEL)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    llm = args.llm or LOCAL_LLM_MODEL
    size = None if args.all else args.sample
    answers = sample_answers(load_mohler(), size, args.seed)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"mohler_{llm.replace(':', '-')}_{'all' if size is None else size}_seed{args.seed}.jsonl"
    done = {}
    if out.exists():
        done = {row["id"]: row for row in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    print(f"Mohler: grading {len(answers)} answers with {llm} ({len(done)} already done) -> {out.relative_to(ROOT)}")

    started = time.perf_counter()
    todo = [row for row in answers.itertuples() if row.id not in done]
    with out.open("a", encoding="utf-8") as handle:
        for count, row in enumerate(todo, 1):
            t0 = time.perf_counter()
            try:
                result, error = grade_with_evidence(row.question, row.student_answer,
                                                    row.instructor_answer, llm_model=llm), None
            except Exception as exc:  # one bad answer should not stop a long run
                result, error = {}, str(exc)[:200]
            # keep the point lists too, so other scoring rules can be studied without re-grading
            record = {"id": row.id, "human": row.human, "score": result.get("score"),
                      "correct": result.get("correct", []), "missing": result.get("missing", []),
                      "seconds": round(time.perf_counter() - t0, 2), "error": error}
            done[row.id] = record
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            eta = (time.perf_counter() - started) / count * (len(todo) - count)
            print(f"\r[grader] {count}/{len(todo)}  eta {eta / 60:5.1f} min", end="", flush=True)
    print()

    rows = [done[i] for i in answers["id"] if i in done]
    summary = {"dataset": "Mohler (nkazi/MohlerASAG, cleaned open-ended)", "llm": llm,
               "answers": len(rows), "seed": args.seed, **metrics(rows)}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  answers graded      {summary['graded']}  (failed {summary['failed']})")
    if "spearman" not in summary:
        print("  Too few graded answers to compute metrics; see the 'error' field in the .jsonl file.")
        return 1
    print(f"  Spearman            {summary['spearman']}")
    print(f"  Pearson             {summary['pearson']}")
    print(f"  QWK (5 levels)      {summary['qwk']}")
    print(f"  MAE (0-5 scale)     {summary['mae']}   constant-mean baseline {summary['mae_constant_baseline']}")
    print(f"  mean score human / grader   {summary['mean_human']} / {summary['mean_grader']}")
    print(f"  median seconds per answer   {summary['median_seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
