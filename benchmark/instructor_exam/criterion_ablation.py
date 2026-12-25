"""Criterion ablation: score the stored judge ratings with one criterion instead of the mean of three.
No model calls; reads benchmark/results/instructor_exam_ds/judge_*_ds*.jsonl and prints pooled and per-set results.
Run from the project root:  python benchmark/instructor_exam/criterion_ablation.py [completeness|relevance|correctness]
"""
import json, sys, tempfile, pathlib
import numpy as np
CRITERION = sys.argv[1] if len(sys.argv) > 1 else "completeness"
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from grade_exam import ROOT, WEIGHTS, load, paper_scores
RESULTS = ROOT / "benchmark" / "results" / "instructor_exam_ds"
q, papers = load()
papers = [p for p in papers if p.get("professor_score") is not None]
tmp = pathlib.Path(tempfile.mkdtemp())
import number_check
from grade_exam import split_question
BY_ID = {p["id"]: p for p in papers}


def numcheck_factor(row):
    """Same factor as regrade_ds.apply_number_check (the stored _numcheck files keep only the product)."""
    paper = BY_ID[row["id"]]
    question = q[paper["question"]]
    text = question["text"]
    if row["part"] != "all":
        context, parts = split_question(text)
        text = context + " " + parts[row["part"]]
    return number_check.factor(question["reference"][row["part"]], text, paper["parts"][row["part"]])[0]
top = lambda p: q[p["question"]].get("max_points", 10)
def stats(d):
    P, M = map(np.array, zip(*d))
    k = cohen_kappa_score(np.round(P/10).astype(int), np.clip(np.round(M/10),0,10).astype(int), weights="quadratic", labels=list(range(11)))
    w = P < 50
    return f"n={len(P)} S={spearmanr(P,M)[0]:.2f} QWK={k:.2f} MAE={np.mean(abs(P-M)):.1f} weak={M[w].mean() if w.any() else float('nan'):.1f}"
for run in ["judge_llama3.2-3b_ds", "judge_llama3-8b_ds", "judge_qwen2.5-3b_ds", "judge_qwen2.5-7b_ds"]:
    for suffix in ["", "_numcheck"]:
        rows = []
        for line in (RESULTS/f"{run}{suffix}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("part_score") is not None and r.get("run1") and not r.get("empty"):
                f = numcheck_factor(r) if suffix else 1.0
                r["part_score"] = f * (r["run1"][CRITERION] + r["run2"][CRITERION]) / 10
                r.pop("part_run1", None); r.pop("part_run2", None)
            rows.append(r)
        out = tmp/f"{run}{suffix}.jsonl"; out.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
        s = paper_scores(out, papers, WEIGHTS["prof"], q)
        d = [(p, 100*p["professor_score"]/top(p), 100*s[p["id"]]["score"]/top(p)) for p in papers if p["id"] in s]
        P = np.array([x[1] for x in d]); M = np.array([x[2] for x in d]); rng = np.random.default_rng(0)
        boot = [spearmanr(P[i], M[i])[0] for i in (rng.integers(0,len(P),len(P)) for _ in range(2000))]
        print(run+suffix, "POOLED", stats([x[1:] for x in d]), "CI", np.round(np.percentile(boot,[2.5,97.5]),2))
        for e in ["midterm1","midterm2","gd","topic","textclass","cluster"]:
            print("   ", e, stats([x[1:] for x in d if x[0]["exam"]==e]))
        new = [x for x in d if x[0]["exam"]=="gd" and x[0]["id"][-4:].isdigit() and 8509 <= int(x[0]["id"][-4:]) <= 8528]
        print("    gd_new", stats([x[1:] for x in new]))
