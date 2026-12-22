"""
Grade the 30 instructor-scored exam papers (benchmark/instructor_exam/answers.jsonl) with the
tutor's graders and compare with the professor's marks (0-10).

Graders (unchanged, exactly as validated on Mohler; no tuning on these papers):
  rubric  Baseline 1: tutor grader grade_with_evidence (llama3.2:1b), reference answer as evidence,
          part score 0..1
  judge   LLM-as-judge from benchmark/external/mohler_judge.py (same prompt, same 3 Mohler few-shot
          examples), 2 runs at temperature 0.3, part score 0..5 (mean of 3 criteria)
          llama3.2:3b = Baseline 2, llama3:8b = main grader

Each paper is graded part by part (a-f): the question context + the part, the reference answer for
that part, and the student's text. An empty part scores 0 without calling the model.
Paper score (0-10) = weighted sum of the part scores. The professor gave no official points per part, so
two schemes are stored and compared: 'equal' (10/6 points per part) and 'b3' (part b = 3 points, the
others 1.4 each; the professor's red marks on P15/P17/P19 suggest b is worth about 3).

Metrics vs professor: Spearman, Pearson, QWK (integer 0-10 levels), MAE (0-10) with a
constant-mean baseline; also per question, and without the 4 papers whose photos miss parts.
Midterm 2 (Lecture 3, questions 'correlation' and 'pearson_spearman', mode 'whole') is graded the same way
but each answer as a whole (students rarely label parts), on the professor's 0-5 scale; answers without a
visible professor mark are graded but left out of the metrics.
Progress is saved after every part; an interrupted run resumes.

Run from the project root:
  python benchmark/instructor_exam/grade_exam.py --grader rubric --llm llama3.2:1b
  python benchmark/instructor_exam/grade_exam.py --grader judge  --llm llama3.2:3b
  python benchmark/instructor_exam/grade_exam.py --grader judge  --llm llama3:8b
  python benchmark/instructor_exam/grade_exam.py --summary        # table of all finished runs
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmark" / "external"))

import numpy as np  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

PARTS = "abcdef"
RESULTS = ROOT / "benchmark" / "results" / "instructor_exam_ds"
WEIGHTS = {"equal": {p: 10 / 6 for p in PARTS},
           "b3": {"a": 1.4, "b": 3.0, "c": 1.4, "d": 1.4, "e": 1.4, "f": 1.4},
           # official points per part from the professor (2026-12-03), different per question
           "prof": {"kmeans": {"a": 1.5, "b": 2.5, "c": 1.5, "d": 2.0, "e": 1.0, "f": 1.5},
                    "dbscan": {"a": 1.5, "b": 2.0, "c": 1.5, "d": 1.5, "e": 1.5, "f": 2.0}}}


def split_question(text: str) -> tuple[str, dict]:
    """Return (shared context, {part letter: part text})."""
    pieces = re.split(r"\(([a-f])\)\s*", text)
    context = pieces[0].strip()
    return context, {pieces[i]: pieces[i + 1].strip() for i in range(1, len(pieces) - 1, 2)}


def load():
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    papers = [json.loads(line) for line in (HERE / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    return questions, papers


def make_grader(kind: str, llm: str, length_note: bool = False):
    if kind == "rubric":
        from agents.tutor import grade_with_evidence

        def grade(question, reference, student):
            result = grade_with_evidence(question, student, reference, llm_model=llm)
            return {"part_score": float(result["score"]), "correct": result.get("correct", []),
                    "missing": result.get("missing", [])}
        return grade

    from mohler_grader import load_mohler, sample_answers
    from mohler_judge import CRITERIA, RUN_SEEDS, build_prompt, judge, pick_examples
    df = load_mohler()
    examples = pick_examples(df, set(sample_answers(df, 300, 42)["id"]), 42)  # same examples as on Mohler

    def grade(question, reference, student):
        prompt = build_prompt(examples, question, reference, student, length_note)
        runs = [judge(prompt, llm, seed) for seed in RUN_SEEDS]
        means = [sum(run.values()) / len(CRITERIA) for run in runs]
        return {"part_score": sum(means) / 2 / 5, "run1": runs[0], "run2": runs[1],
                "part_run1": means[0] / 5, "part_run2": means[1] / 5}
    return grade


def run(kind: str, llm: str, tag: str = "", length_note: bool = False) -> Path:
    questions, papers = load()
    grade = make_grader(kind, llm, length_note)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{kind}_{llm.replace(':', '-')}{'_' + tag if tag else ''}.jsonl"
    done = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("part_score") is not None:  # failed parts (e.g. laptop asleep) are graded again
                done[(row["id"], row["part"])] = row
    jobs = [(paper, part) for paper in papers for part in paper["parts"] if (paper["id"], part) not in done]
    print(f"{kind} {llm}: {len(papers)} papers, {len(jobs)} parts to grade -> {out.relative_to(ROOT)}")
    split = {name: split_question(q["text"]) for name, q in questions.items() if q.get("mode") != "whole"}
    started = time.perf_counter()
    with out.open("a", encoding="utf-8") as handle:
        for count, (paper, part) in enumerate(jobs, 1):
            t0 = time.perf_counter()
            student = paper["parts"].get(part, "").strip()
            record = {"id": paper["id"], "part": part, "error": None}
            if not student:
                record.update({"part_score": 0.0, "empty": True})
                if kind == "judge":
                    record.update({"part_run1": 0.0, "part_run2": 0.0})
            else:
                if part == "all":  # whole-answer question (midterm 2)
                    question = questions[paper["question"]]["text"]
                else:
                    context, part_texts = split[paper["question"]]
                    question = f"{context} ({part}) {part_texts[part]}"
                reference = questions[paper["question"]]["reference"][part]
                try:
                    record.update(grade(question, reference, student))
                except Exception as exc:  # one bad part should not stop the run
                    record.update({"part_score": None, "error": str(exc)[:200]})
            record["seconds"] = round(time.perf_counter() - t0, 2)
            done[(paper["id"], part)] = record
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            eta = (time.perf_counter() - started) / count * (len(jobs) - count)
            print(f"\r[{kind} {llm}] {count}/{len(jobs)}  eta {eta / 60:5.1f} min", end="", flush=True)
    print()
    return out


def weights_for(question: dict, scheme: dict, name: str = "") -> dict:
    if question.get("mode") == "whole":
        return {"all": question["max_points"]}
    if "points" in question:  # official points printed on the sheet (quiz 1), the same in every scheme
        return question["points"]
    return scheme.get(name, scheme) if name in scheme else scheme


def paper_scores(path: Path, papers: list[dict], weights: dict, questions: dict) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    by_paper = {}
    for row in rows:  # a later successful retry replaces an earlier failure
        if row["part_score"] is not None or row["part"] not in by_paper.get(row["id"], {}):
            by_paper.setdefault(row["id"], {})[row["part"]] = row
    result = {}
    for paper in papers:
        parts = by_paper.get(paper["id"], {})
        names = list(paper["parts"])
        if any(p not in parts for p in names) or any(parts[p]["part_score"] is None for p in names):
            continue
        w = weights_for(questions[paper["question"]], weights, paper["question"])
        entry = {"score": sum(w[p] * parts[p]["part_score"] for p in names),
                 "parts": {p: round(w[p] * parts[p]["part_score"], 2) for p in names}}
        if all("part_run1" in parts[p] for p in names):
            entry["run1"] = sum(w[p] * parts[p]["part_run1"] for p in names)
            entry["run2"] = sum(w[p] * parts[p]["part_run2"] for p in names)
        entry["seconds"] = sum(parts[p]["seconds"] for p in names if not parts[p].get("empty"))
        result[paper["id"]] = entry
    return result


def agreement(prof: np.ndarray, machine: np.ndarray, max_points: int = 10) -> dict:
    return {
        "n": int(len(prof)),
        "spearman": round(float(spearmanr(prof, machine).statistic), 3),
        "pearson": round(float(pearsonr(prof, machine).statistic), 3),
        "qwk": round(float(cohen_kappa_score(np.rint(prof).astype(int), np.rint(machine).astype(int),
                                             weights="quadratic", labels=list(range(max_points + 1)))), 3),
        "mae": round(float(np.mean(np.abs(prof - machine))), 2),
        "mae_constant_baseline": round(float(np.mean(np.abs(prof - prof.mean()))), 2),
        "mean_professor": round(float(prof.mean()), 2),
        "mean_grader": round(float(machine.mean()), 2),
        "within_1_point": int(np.sum(np.abs(prof - machine) <= 1)),
        "within_2_points": int(np.sum(np.abs(prof - machine) <= 2)),
    }


def summarize(path: Path) -> dict:
    questions, papers = load()
    summary = {"file": path.name,
               "schemes": {name: summarize_scheme(path, papers, w, questions) for name, w in WEIGHTS.items()}}
    path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


DOUBTFUL_M2 = {"M2-13", "M2-14", "M2-19"}  # no red marks -> full marks by the professor's rule; sensitivity check only

SUBSETS = {  # name -> (filter, max points)
    "all": (lambda p: p["exam"] == "midterm1", 10),
    "dbscan": (lambda p: p["question"] == "dbscan", 10),
    "kmeans": (lambda p: p["question"] == "kmeans", 10),
    "m2_all": (lambda p: p["exam"] == "midterm2", 5),
    "m2_correlation": (lambda p: p["question"] == "correlation", 5),
    "m2_pearson_spearman": (lambda p: p["question"] == "pearson_spearman", 5),
    "quiz1": (lambda p: p["exam"] == "quiz1", 15),  # Text Mining mini quiz 1, papers out of 15
    "gd": (lambda p: p["exam"] == "gd", 10),  # gradient descent for SLR (exam part II), papers out of 10
    "cluster": (lambda p: p["exam"] == "cluster", 7),  # cluster evaluation (text mining test 2), papers out of 7
    "topic": (lambda p: p["exam"] == "topic", 10),  # topic modeling (text mining exam part 1), papers out of 10
    "textclass": (lambda p: p["exam"] == "textclass", 20),  # text classification (exam part 2), out of 20; number-check test set
}


def summarize_scheme(path: Path, papers: list[dict], weights: dict, questions: dict) -> dict:
    scores = paper_scores(path, papers, weights, questions)
    graded = [p for p in papers if p["id"] in scores]
    marked = [p for p in graded if p["professor_score"] is not None]
    subsets = {name: ([p for p in marked if keep(p)], top) for name, (keep, top) in SUBSETS.items()}
    summary = {"weights": weights, "papers_graded": len(graded)}
    for name, (subset, top) in subsets.items():
        if len(subset) >= 3:
            prof = np.array([p["professor_score"] for p in subset], dtype=float)
            machine = np.array([scores[p["id"]]["score"] for p in subset])
            summary[name] = agreement(prof, machine, top)
    # midterm 2 on the whole paper: grader Q11 + Q12 (0-10) vs the professor's paper total
    by_paper = {}
    for p in graded:
        if p["exam"] == "midterm2" and p.get("paper_total") is not None:
            by_paper.setdefault(p["paper"], []).append(p)
    pairs = [(group[0]["paper_total"], sum(scores[x["id"]]["score"] for x in group))
             for group in by_paper.values() if len(group) == 2]
    if len(pairs) >= 3:
        summary["m2_papers"] = agreement(np.array([a for a, _ in pairs], dtype=float), np.array([b for _, b in pairs]), 10)
    # without the 3 papers whose totals (no red marks on the photo) look inconsistent with the answers
    pairs = [(group[0]["paper_total"], sum(scores[x["id"]]["score"] for x in group))
             for name, group in by_paper.items() if len(group) == 2 and name not in DOUBTFUL_M2]
    if len(pairs) >= 3:
        summary["m2_papers_no_doubtful"] = agreement(
            np.array([a for a, _ in pairs], dtype=float), np.array([b for _, b in pairs]), 10)
    for exam, prefix in (("midterm1", ""), ("midterm2", "m2_"), ("quiz1", "q1_"), ("gd", "gd_"), ("cluster", "ce_"), ("topic", "tm_"), ("textclass", "tc_")):  # stability per exam (different scales)
        group = [p for p in graded if p["exam"] == exam and "run1" in scores[p["id"]]]
        if len(group) >= 3:
            r1 = np.rint([scores[p["id"]]["run1"] for p in group]).astype(int)
            r2 = np.rint([scores[p["id"]]["run2"] for p in group]).astype(int)
            summary[f"{prefix}stability_kappa_quadratic"] = round(float(cohen_kappa_score(r1, r2, weights="quadratic")), 3)
            summary[f"{prefix}stability_mean_abs_diff"] = round(float(np.mean(np.abs(
                np.array([scores[p["id"]]["run1"] - scores[p["id"]]["run2"] for p in group])))), 2)
        times = [scores[p["id"]]["seconds"] for p in graded if p["exam"] == exam]
        if times:
            key = {"midterm1": "median_seconds_per_paper", "midterm2": "m2_median_seconds_per_answer",
                   "quiz1": "q1_median_seconds_per_paper", "gd": "gd_median_seconds_per_paper",
                   "cluster": "ce_median_seconds_per_paper",
                   "topic": "tm_median_seconds_per_paper", "textclass": "tc_median_seconds_per_paper"}[exam]
            summary[key] = round(float(np.median(times)), 1)
    summary.setdefault("median_seconds_per_paper", 0.0)
    summary["papers"] = [{"id": p["id"], "exam": p["exam"], "question": p["question"], "professor": p["professor_score"],
                          "grader": round(float(scores[p["id"]]["score"]), 2), "parts": scores[p["id"]]["parts"]}
                         for p in graded]
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grader", choices=["rubric", "judge"])
    parser.add_argument("--llm")
    parser.add_argument("--tag", default="", help="name of a new run, e.g. v2 (saved in a separate file)")
    parser.add_argument("--length-note", action="store_true",
                        help="judge only: add the 'longer is not better' sentence (use with a --tag)")
    parser.add_argument("--summary", action="store_true", help="only print the table of finished runs")
    args = parser.parse_args()
    if not args.summary:
        if not (args.grader and args.llm):
            parser.error("--grader and --llm are required")
        if args.grader == "judge":
            parser.error("the judge is run with regrade_ds.py (data science prompt)")
        run(args.grader, args.llm, args.tag, args.length_note)
    for path in sorted(RESULTS.glob("*.jsonl")):
        for scheme, s in summarize(path)["schemes"].items():
            if not s["papers_graded"]:
                continue
            print(f"\n{path.stem} [{scheme}]  ({s['papers_graded']} papers, "
                  f"median {s['median_seconds_per_paper']} s/paper)")
            for name in [*SUBSETS, "m2_papers", "m2_papers_no_doubtful"]:
                if name in s:
                    m = s[name]
                    print(f"  {name:16} n={m['n']:2}  Spearman {m['spearman']:6}  Pearson {m['pearson']:6}  "
                          f"QWK {m['qwk']:6}  MAE {m['mae']:5} (baseline {m['mae_constant_baseline']})  "
                          f"mean prof/grader {m['mean_professor']}/{m['mean_grader']}  "
                          f"within 1/2 pts {m['within_1_point']}/{m['within_2_points']}")
            for prefix in ("", "m2_", "q1_", "gd_", "ce_", "tm_", "tc_"):
                if f"{prefix}stability_kappa_quadratic" in s:
                    print(f"  {prefix or 'm1_'}stability quadratic kappa {s[prefix + 'stability_kappa_quadratic']}, "
                          f"mean |run1-run2| {s[prefix + 'stability_mean_abs_diff']} points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
