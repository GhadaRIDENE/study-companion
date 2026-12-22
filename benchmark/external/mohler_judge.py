"""
LLM-as-judge on the Mohler short-answer dataset (second grader, next to the rubric grader).

For each student answer, a local Ollama model (default llama3.2:3b) receives the question,
the instructor's (gold) answer and the student answer, with 3 Mohler examples in the prompt
to calibrate the score range. It scores three criteria from 0 to 5:
  correctness   are the student's statements factually right?
  completeness  how much of the gold answer's key content is covered?
  relevance     does the answer address the question asked?
The answer's score is the mean of the three. Each answer is judged twice at temperature 0.3
(different seeds) and the two scores are averaged.

Reported against the human scores (mean of two graders, 0-5): Spearman, Pearson, QWK, MAE,
on the same 300 answers (seed 42) as benchmark/external/mohler_grader.py.
Judge stability: Cohen's kappa (unweighted and quadratic) between run 1 and run 2.

The 3 few-shot examples are taken from Mohler answers outside the evaluated sample.
Progress is saved after every answer; an interrupted run resumes where it stopped.

Run from the project root:
  python benchmark/external/mohler_judge.py --sample 10          # smoke test
  python benchmark/external/mohler_judge.py                      # 300 answers, llama3.2:3b
  python benchmark/external/mohler_judge.py --llm llama3:8b      # if 3b is too unstable
"""

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

from mohler_grader import RESULTS, load_mohler, sample_answers  # noqa: E402

OLLAMA_URL = "http://localhost:11434/api/generate"
TEMPERATURE = 0.3
RUN_SEEDS = (1, 2)
CRITERIA = ("correctness", "completeness", "relevance")
SCHEMA = {
    "type": "object",
    "properties": {name: {"type": "integer", "minimum": 0, "maximum": 5} for name in CRITERIA},
    "required": list(CRITERIA),
}

INSTRUCTIONS = """You are an experienced teacher grading short student answers in a computer science course.
Compare the student answer with the reference answer and score three criteria, each an integer from 0 to 5:
- correctness: are the statements in the student answer factually correct? (5 = no errors, 0 = all wrong)
- completeness: how much of the key content of the reference answer does the student cover? (5 = all, 0 = none)
- relevance: does the student answer address the question that was asked? (5 = fully on topic, 0 = off topic)
The student does not need to use the same words as the reference: the same meaning in other words is fully correct.
Return only a JSON object with the keys correctness, completeness and relevance."""

# Length-bias check (supervisor's suggestion, 2026-12-03): one extra sentence, used only with --length-note.
LENGTH_NOTE = ("A longer answer is not necessarily better. Score only the correctness and completeness of the "
               "content, not how much the student wrote.")


def pick_examples(df, exclude_ids, seed: int) -> list[dict]:
    """Three short Mohler answers outside the evaluated sample: one high, one middle, one low human score."""
    pool = df[~df["id"].isin(exclude_ids) & (df["student_answer"].str.len() < 220)]
    examples, used_questions = [], set()
    for low, high in ((4.75, 5.0), (2.5, 3.5), (0.0, 1.5)):
        band = pool[(pool["human"] >= low) & (pool["human"] <= high) & ~pool["question"].isin(used_questions)]
        row = band.sample(1, random_state=seed).iloc[0]
        used_questions.add(row["question"])
        examples.append({"id": row["id"], "question": row["question"], "reference": row["instructor_answer"],
                         "student": row["student_answer"], "score": int(round(row["human"]))})
    return examples


def build_prompt(examples: list[dict], question: str, reference: str, student: str,
                 length_note: bool = False) -> str:
    instructions = f"{INSTRUCTIONS}\n{LENGTH_NOTE}" if length_note else INSTRUCTIONS
    parts = [instructions, "", "Examples (scored by human teachers):"]
    for number, ex in enumerate(examples, 1):
        scores = json.dumps({name: ex["score"] for name in CRITERIA})
        parts += [f"Example {number}", f"Question: {ex['question']}", f"Reference answer: {ex['reference']}",
                  f"Student answer: {ex['student']}", f"Scores: {scores}", ""]
    parts += ["Now grade this answer.", f"Question: {question}", f"Reference answer: {reference}",
              f"Student answer: {student}", "Scores:"]
    return "\n".join(parts)


def judge_once(prompt: str, llm: str, seed: int) -> dict:
    payload = {"model": llm, "prompt": prompt, "stream": False, "format": SCHEMA, "keep_alive": "30m",
               "options": {"temperature": TEMPERATURE, "seed": seed, "num_predict": 60, "num_ctx": 4096}}
    request = Request(OLLAMA_URL, data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        result = json.loads(json.load(response).get("response", "{}"))
    scores = {name: int(result[name]) for name in CRITERIA}
    if not all(0 <= value <= 5 for value in scores.values()):
        raise ValueError(f"score out of range: {scores}")
    return scores


def judge(prompt: str, llm: str, seed: int) -> dict:
    for attempt in range(2):  # one retry on malformed output
        try:
            return judge_once(prompt, llm, seed + 100 * attempt)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            if attempt == 1:
                raise


def metrics(rows: list[dict]) -> dict:
    graded = [row for row in rows if row.get("score") is not None]
    if len(graded) < 2:
        return {"graded": len(graded), "failed": len(rows) - len(graded)}
    human = np.array([row["human"] for row in graded])
    machine = np.array([row["score"] for row in graded])
    levels = lambda x: np.rint(np.asarray(x) / 5 * 4).astype(int)  # noqa: E731  same 5 levels as the rubric grader
    run1 = np.array([row["score_run1"] for row in graded])
    run2 = np.array([row["score_run2"] for row in graded])
    r1, r2 = np.rint(run1).astype(int), np.rint(run2).astype(int)  # 0..5 integer scores per run
    per_criterion = {name: round(float(np.mean([(row["run1"][name] + row["run2"][name]) / 2 for row in graded])), 2)
                     for name in CRITERIA}
    return {
        "graded": len(graded),
        "failed": len(rows) - len(graded),
        "spearman": round(float(spearmanr(human, machine).statistic), 3),
        "pearson": round(float(pearsonr(human, machine).statistic), 3),
        "qwk": round(float(cohen_kappa_score(levels(human), levels(machine), weights="quadratic")), 3),
        "mae": round(float(np.mean(np.abs(human - machine))), 3),
        "mae_constant_baseline": round(float(np.mean(np.abs(human - human.mean()))), 3),
        "mean_human": round(float(human.mean()), 2),
        "mean_judge": round(float(machine.mean()), 2),
        "mean_per_criterion": per_criterion,
        "stability_kappa": round(float(cohen_kappa_score(r1, r2)), 3),
        "stability_kappa_quadratic": round(float(cohen_kappa_score(r1, r2, weights="quadratic")), 3),
        "stability_exact_agreement": round(float(np.mean(r1 == r2)), 3),
        "median_seconds": round(float(np.median([row["seconds"] for row in graded])), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=int, default=300)
    parser.add_argument("--llm", default="llama3.2:3b")
    parser.add_argument("--seed", type=int, default=42, help="same seed as the rubric grader run")
    parser.add_argument("--length-note", action="store_true",
                        help="add the 'longer is not better' sentence to the prompt (separate result file)")
    args = parser.parse_args()

    df = load_mohler()
    answers = sample_answers(df, args.sample, args.seed)
    # few-shot examples come from outside the 300-answer sample, so they are never graded
    excluded = set(sample_answers(df, 300, args.seed)["id"]) | set(answers["id"])
    examples = pick_examples(df, excluded, args.seed)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / (f"judge_{args.llm.replace(':', '-')}_{args.sample}_seed{args.seed}"
                     f"{'_lengthnote' if args.length_note else ''}.jsonl")
    done = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["id"]] = row
    print(f"Judge {args.llm}: {len(answers)} answers x 2 runs ({len(done)} done) -> {out.relative_to(ROOT)}")
    print("Few-shot examples (human score):", [(ex["id"], ex["score"]) for ex in examples])

    todo = [row for row in answers.itertuples() if row.id not in done]
    started = time.perf_counter()
    with out.open("a", encoding="utf-8") as handle:
        for count, row in enumerate(todo, 1):
            t0 = time.perf_counter()
            prompt = build_prompt(examples, row.question, row.instructor_answer, row.student_answer, args.length_note)
            record = {"id": row.id, "human": row.human, "error": None}
            try:
                runs = [judge(prompt, args.llm, seed) for seed in RUN_SEEDS]
                means = [sum(run.values()) / len(CRITERIA) for run in runs]
                record.update({"run1": runs[0], "run2": runs[1], "score_run1": round(means[0], 3),
                               "score_run2": round(means[1], 3), "score": round(sum(means) / 2, 3)})
            except Exception as exc:  # one bad answer should not stop a long run
                record.update({"score": None, "error": str(exc)[:200]})
            record["seconds"] = round(time.perf_counter() - t0, 2)
            done[row.id] = record
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            eta = (time.perf_counter() - started) / count * (len(todo) - count)
            print(f"\r[judge] {count}/{len(todo)}  eta {eta / 60:5.1f} min", end="", flush=True)
    print()

    rows = [done[i] for i in answers["id"] if i in done]
    summary = {"dataset": "Mohler (nkazi/MohlerASAG, cleaned open-ended)", "judge": args.llm, "length_note": args.length_note,
               "temperature": TEMPERATURE, "runs": len(RUN_SEEDS), "few_shot_ids": [ex["id"] for ex in examples],
               "answers": len(rows), "seed": args.seed, **metrics(rows)}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if "spearman" not in summary:
        print("Too few judged answers; see the 'error' field in the .jsonl file.")
        return 1
    print(f"\n  answers judged      {summary['graded']}  (failed {summary['failed']})")
    print(f"  Spearman            {summary['spearman']}")
    print(f"  Pearson             {summary['pearson']}")
    print(f"  QWK (5 levels)      {summary['qwk']}")
    print(f"  MAE (0-5)           {summary['mae']}   constant-mean baseline {summary['mae_constant_baseline']}")
    print(f"  mean human / judge  {summary['mean_human']} / {summary['mean_judge']}   per criterion {summary['mean_per_criterion']}")
    print(f"  stability kappa     {summary['stability_kappa']} (quadratic {summary['stability_kappa_quadratic']}, "
          f"exact agreement {summary['stability_exact_agreement']})")
    print(f"  median seconds per answer (2 runs)  {summary['median_seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
