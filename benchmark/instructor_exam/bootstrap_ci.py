"""95% bootstrap confidence intervals (2000 resamples, seed 0) for the main agreement numbers.
Run from the project root: python benchmark/instructor_exam/bootstrap_ci.py"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from grade_exam import WEIGHTS, load, paper_scores  # noqa: E402

RES = ROOT / "benchmark" / "results"
B, rng = 2000, np.random.default_rng(0)


def ci(human, judge, qwk_levels, labels=None):
    human, judge = np.asarray(human, float), np.asarray(judge, float)
    def stats(h, j):
        return (spearmanr(h, j).statistic,
                cohen_kappa_score(qwk_levels(h), qwk_levels(j), weights="quadratic", labels=labels))
    point = stats(human, judge)
    boot = []
    for _ in range(B):
        idx = rng.integers(0, len(human), len(human))
        if len(set(human[idx])) > 1 and len(set(judge[idx])) > 1:
            boot.append(stats(human[idx], judge[idx]))
    boot = np.array(boot)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return {"n": len(human), "spearman": [round(point[0], 2), round(lo[0], 2), round(hi[0], 2)],
            "qwk": [round(point[1], 2), round(lo[1], 2), round(hi[1], 2)]}


mohler_levels = lambda x: np.rint(np.clip(x, 0, 5) / 5 * 4).astype(int)  # noqa: E731
out = {}
rows = [json.loads(l) for l in (RES / "external" / "judge_llama3-8b_300_seed42.jsonl").read_text(encoding="utf-8").splitlines()]
rows = [r for r in rows if r.get("score") is not None]
human = [r["human"] for r in rows]
out["mohler_8b_mean"] = ci(human, [r["score"] for r in rows], mohler_levels)
out["mohler_8b_completeness"] = ci(human, [(r["run1"]["completeness"] + r["run2"]["completeness"]) / 2 for r in rows], mohler_levels)
sb = json.loads((RES / "external" / "sbert_baseline_300_seed42.json").read_text(encoding="utf-8"))
keep = {r["id"] for r in rows}
pairs = [(h, c) for i, h, c in zip(sb["id"], sb["human"], sb["sentence-transformers/all-MiniLM-L6-v2"]) if i in keep]
out["mohler_sbert_minilm_spearman_only"] = ci([p[0] for p in pairs], [p[1] * 5 for p in pairs], mohler_levels)
questions, papers = load()
scores = paper_scores(RES / "instructor_exam_ds" / "judge_llama3-8b_ds.jsonl", papers, WEIGHTS["prof"], questions)
for exam, top in (("midterm1", 10), ("midterm2", 5)):
    group = [p for p in papers if p["exam"] == exam and p["professor_score"] is not None and p["id"] in scores]
    out[f"{exam}_8b"] = ci([float(p["professor_score"]) for p in group], [scores[p["id"]]["score"] for p in group],
                           lambda x: np.rint(x).astype(int), labels=list(range(top + 1)))
(RES / "bootstrap_ci.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for k, v in out.items():
    print(f"{k:36} n={v['n']:3}  Spearman {v['spearman'][0]} [{v['spearman'][1]}, {v['spearman'][2]}]   QWK {v['qwk'][0]} [{v['qwk'][1]}, {v['qwk'][2]}]")
