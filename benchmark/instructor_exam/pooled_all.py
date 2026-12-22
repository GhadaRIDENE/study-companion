"""
All instructor-marked answers together (one pooled test), for every grader with and without the number check.
Each answer is put on the same scale: % of its maximum (midterm 1 papers /10 with the professor's points per part,
midterm 2 answers /5, gradient descent /10, cluster /7, topic /10, text classification /20). Quiz 1 is excluded.
Metrics: Spearman and Pearson on %, QWK on 0-10 levels (% / 10, rounded), MAE in %, 95% bootstrap CI
(2,000 resamples of answers), mean of the per-exam Spearman (ranking inside each exam only), weak answers (<50%).
Run from the project root: python benchmark/instructor_exam/pooled_all.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade_exam import RESULTS, WEIGHTS, load, paper_scores  # noqa: E402

RUNS = ["judge_llama3-8b_ds", "judge_llama3-8b_ds_numcheck", "judge_llama3.2-3b_ds", "judge_llama3.2-3b_ds_numcheck",
        "judge_qwen2.5-7b_ds", "judge_qwen2.5-7b_ds_numcheck",
        "rubric_llama3.2-1b_v2", "rubric_llama3.2-1b_v2_numcheck"]


def main() -> int:
    questions, papers = load()
    papers = [p for p in papers if p.get("professor_score") is not None]
    rng = np.random.default_rng(0)
    out = {}
    for run in RUNS:
        scores = paper_scores(RESULTS / f"{run}.jsonl", papers, WEIGHTS["prof"], questions)
        rows = []
        for p in papers:
            if p["id"] in scores:
                top = questions[p["question"]].get("max_points", 10)
                rows.append((p["exam"], 100 * p["professor_score"] / top, 100 * scores[p["id"]]["score"] / top))
        exam = np.array([r[0] for r in rows]); P = np.array([r[1] for r in rows]); M = np.array([r[2] for r in rows])
        boot = []
        for _ in range(2000):
            i = rng.integers(0, len(P), len(P))
            boot.append(spearmanr(P[i], M[i])[0])
        qwk = cohen_kappa_score(np.round(P / 10).astype(int), np.clip(np.round(M / 10), 0, 10).astype(int),
                                weights="quadratic", labels=list(range(11)))
        within = [spearmanr(P[exam == e], M[exam == e])[0] for e in sorted(set(exam))]
        weak = P < 50
        out[run] = {"n": len(P), "spearman": spearmanr(P, M)[0], "ci": list(np.percentile(boot, [2.5, 97.5])),
                    "pearson": pearsonr(P, M)[0], "qwk": qwk, "mae_pct": float(np.mean(abs(P - M))),
                    "prof_mean": P.mean(), "grader_mean": M.mean(), "within_exam_spearman": float(np.mean(within)),
                    "weak_n": int(weak.sum()), "weak_prof": P[weak].mean(), "weak_grader": M[weak].mean(),
                    "per_exam": {e: {"n": int((exam == e).sum()), "spearman": spearmanr(P[exam == e], M[exam == e])[0],
                                     "mae_pct": float(np.mean(abs(P[exam == e] - M[exam == e]))),
                                     "prof_mean": P[exam == e].mean(), "grader_mean": M[exam == e].mean()}
                                 for e in sorted(set(exam))}}
        s = out[run]
        print(f"{run:32s} n={s['n']} Spearman {s['spearman']:.2f} [{s['ci'][0]:.2f},{s['ci'][1]:.2f}] "
              f"QWK {s['qwk']:.2f} MAE {s['mae_pct']:.1f}% mean {s['prof_mean']:.1f}/{s['grader_mean']:.1f}% "
              f"within-exam rho {s['within_exam_spearman']:.2f} weak n={s['weak_n']} "
              f"{s['weak_prof']:.1f}->{s['weak_grader']:.1f}%")
        for e, v in s["per_exam"].items():
            print(f"    {e:12s} n={v['n']:3d} Spearman {v['spearman']:.2f} MAE {v['mae_pct']:.1f}% "
                  f"mean {v['prof_mean']:.1f}/{v['grader_mean']:.1f}%")
    (RESULTS / "pooled_all.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
