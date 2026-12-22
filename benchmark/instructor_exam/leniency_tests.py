"""Two checks on the 8b judge's leniency (no new grading; uses the existing original-prompt runs).
Test 1: score with one criterion only (correctness / completeness / relevance) instead of the mean of three.
Test 2: linear calibration of the judge score: (a) fitted on Mohler only, applied to the exams;
        (b) leave-one-paper-out on each exam (each paper is predicted by a fit on the other papers).
Run from the project root: python benchmark/instructor_exam/leniency_tests.py"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from grade_exam import WEIGHTS, load, weights_for  # noqa: E402

RES = ROOT / "benchmark" / "results"
CRITERIA = ("correctness", "completeness", "relevance")


def metrics(human, judge, top, mohler=False) -> dict:
    human, judge = np.asarray(human, float), np.asarray(judge, float)
    lv = (lambda x: np.rint(x / 5 * 4).astype(int)) if mohler else (lambda x: np.rint(x).astype(int))
    weak = human <= top / 2
    return {"spearman": round(float(spearmanr(human, judge).statistic), 3),
            "qwk": round(float(cohen_kappa_score(lv(human), lv(judge), weights="quadratic",
                                                 labels=None if mohler else list(range(top + 1)))), 3),
            "mae": round(float(np.mean(np.abs(judge - human))), 2),
            "mean_judge": round(float(judge.mean()), 2), "mean_human": round(float(human.mean()), 2),
            "within_1": int(np.sum(np.abs(judge - human) <= 1)), "n": len(human),
            "weak_n": int(weak.sum()), "weak_over": round(float(np.mean(judge[weak] - human[weak])), 2)}


def crit_score(row, crit) -> float:  # 0..1, mean of the two runs; 'mean' = the normal judge score
    if row.get("empty"):
        return 0.0
    if crit == "mean":
        return row["part_score"]
    return (row["run1"][crit] + row["run2"][crit]) / 10


def mohler_rows():
    rows = [json.loads(l) for l in (RES / "external" / "judge_llama3-8b_300_seed42.jsonl").read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r.get("score") is not None]


def exam_data(crit):
    questions, papers = load()
    rows = {}
    for line in (RES / "instructor_exam_ds" / "judge_llama3-8b_ds.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["part_score"] is not None:
            rows[(r["id"], r["part"])] = r
    out = {}
    for exam, top in (("midterm1", 10), ("midterm2", 5)):
        items = []
        for p in papers:
            if p["exam"] != exam or p["professor_score"] is None:
                continue
            w = weights_for(questions[p["question"]], WEIGHTS["prof"], p["question"])
            score = sum(w[part] * crit_score(rows[(p["id"], part)], crit) for part in p["parts"])
            items.append({"id": p["id"], "group": p.get("paper", p["id"]), "human": float(p["professor_score"]),
                          "judge": score})
        out[exam] = (items, top)
    return out


def fit(x, y):
    b, a = np.polyfit(x, y, 1)
    return a, b


def main():
    report = {"test1_criteria": {}, "test2_calibration": {}}
    # ---- Test 1
    mrows = mohler_rows()
    for crit in ("mean", *CRITERIA):
        human = [r["human"] for r in mrows]
        judge = [r["score"] if crit == "mean" else (r["run1"][crit] + r["run2"][crit]) / 2 for r in mrows]
        entry = {"mohler": metrics(human, judge, 5, mohler=True)}
        for exam, (items, top) in exam_data(crit).items():
            entry[exam] = metrics([i["human"] for i in items], [i["judge"] for i in items], top)
        report["test1_criteria"][crit] = entry
    # ---- Test 2 (on the normal judge score)
    a, b = fit([r["score"] for r in mrows], [r["human"] for r in mrows])
    report["test2_calibration"]["mohler_fit"] = {"a": round(a, 3), "b": round(b, 3)}
    for exam, (items, top) in exam_data("mean").items():
        human = np.array([i["human"] for i in items])
        judge = np.array([i["judge"] for i in items])
        res = {"original": metrics(human, judge, top)}
        res["mohler_fit"] = metrics(human, np.clip((a + b * judge / top * 5) / 5 * top, 0, top), top)
        groups = np.array([i["group"] for i in items])
        loo = np.empty_like(judge)
        for g in set(groups):
            keep = groups != g
            ga, gb = fit(judge[keep], human[keep])
            loo[~keep] = np.clip(ga + gb * judge[~keep], 0, top)
        res["leave_one_out"] = metrics(human, loo, top)
        fa, fb = fit(judge, human)
        res["fit_on_all_papers"] = {"a": round(fa, 3), "b": round(fb, 3)}
        report["test2_calibration"][exam] = res
    (RES / "leniency_tests.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
