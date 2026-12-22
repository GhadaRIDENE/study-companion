"""Length-bias check (supervisor's request, 2026-12-03).
Spearman between answer length (words) and score, for the human, the 8b judge with the original
prompt, and the 8b judge with the 'longer is not better' sentence (--length-note runs).
Run from the project root: python benchmark/instructor_exam/length_bias.py"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "benchmark" / "external"))
from grade_exam import WEIGHTS, load, paper_scores  # noqa: E402
from mohler_grader import load_mohler  # noqa: E402

RES = ROOT / "benchmark" / "results"
rho = lambda a, b: round(float(spearmanr(a, b).statistic), 3)  # noqa: E731
words = lambda text: len(str(text).split())  # noqa: E731


def block(length, human, judges: dict, top: int, levels=None) -> dict:
    out = {"n": len(human), "length_vs_human": rho(length, human)}
    for name, judge in judges.items():
        err = judge - human
        lv = levels or (lambda x: np.rint(x).astype(int))
        out[name] = {"length_vs_judge": rho(length, judge), "length_vs_error": rho(length, err),
                     "spearman": rho(human, judge), "mae": round(float(np.mean(np.abs(err))), 3),
                     "qwk": round(float(cohen_kappa_score(lv(human), lv(judge), weights="quadratic",
                                                          labels=None if levels else list(range(top + 1)))), 3),
                     "mean_judge": round(float(judge.mean()), 2)}
    out["mean_human"] = round(float(np.mean(human)), 2)
    return out


def mohler() -> dict:
    df = load_mohler().set_index("id")
    files = {"original": "judge_llama3-8b_300_seed42.jsonl", "length_note": "judge_llama3-8b_300_seed42_lengthnote.jsonl"}
    runs = {}
    for name, f in files.items():
        rows = {}
        for line in (RES / "external" / f).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("score") is not None:
                rows[r["id"]] = r
        runs[name] = rows
    ids = sorted(set(runs["original"]) & set(runs["length_note"]))
    length = np.array([words(df.loc[i, "student_answer"]) for i in ids])
    human = np.array([runs["original"][i]["human"] for i in ids])
    judges = {n: np.array([runs[n][i]["score"] for i in ids]) for n in runs}
    return block(length, human, judges, 5, levels=lambda x: np.rint(np.asarray(x) / 5 * 4).astype(int))


def exams() -> dict:
    questions, papers = load()
    files = {"original": "judge_llama3-8b_v2.jsonl", "length_note": "judge_llama3-8b_lengthnote.jsonl"}
    scores = {n: paper_scores(RES / "instructor_exam" / f, papers, WEIGHTS["prof"], questions) for n, f in files.items()}
    out = {}
    for exam, top in (("midterm1", 10), ("midterm2", 5)):
        group = [p for p in papers if p["exam"] == exam and p["professor_score"] is not None
                 and all(p["id"] in s for s in scores.values())]
        length = np.array([sum(words(t) for t in p["parts"].values()) for p in group])
        human = np.array([float(p["professor_score"]) for p in group])
        judges = {n: np.array([s[p["id"]]["score"] for p in group]) for n, s in scores.items()}
        out[exam] = block(length, human, judges, top)
        if exam == "midterm1":  # over-scoring of weak papers (professor <= 5)
            weak = human <= 5
            out[exam]["weak_papers"] = {"n": int(weak.sum()), **{n: round(float(np.mean(j[weak] - human[weak])), 2)
                                                                for n, j in judges.items()}}
    return out


if __name__ == "__main__":
    result = {"mohler": mohler()}  # the length sentence was tested on Mohler only
    (RES / "length_bias.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
