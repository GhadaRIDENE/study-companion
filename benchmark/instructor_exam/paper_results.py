"""Print the grading results of the paper (Section 5 and Appendix D) from the stored judge outputs.
No model calls. Run from the project root after the three judges have been run (regrade_ds.py):
  python benchmark/instructor_exam/paper_results.py
"""
import json
import pathlib
import sys
import tempfile

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from grade_exam import RESULTS, WEIGHTS, load, paper_scores  # noqa: E402

JUDGES = {"Llama 3B": "judge_llama3.2-3b_ds", "Llama 8B": "judge_llama3-8b_ds", "Qwen 7B": "judge_qwen2.5-7b_ds"}
RUBRIC = "rubric_llama3.2-1b_v2"
SETS = ["midterm1", "midterm2", "gd", "topic", "textclass", "cluster"]
questions, papers = load()
papers = [p for p in papers if p.get("professor_score") is not None]
tmp = pathlib.Path(tempfile.mkdtemp())


def percent_scores(path):
    """(papers, instructor %, judge %) for the papers graded in this run."""
    scores = paper_scores(path, papers, WEIGHTS["prof"], questions)
    rows = [(p, 100 * p["professor_score"] / questions[p["question"]].get("max_points", 10),
             100 * scores[p["id"]]["score"] / questions[p["question"]].get("max_points", 10))
            for p in papers if p["id"] in scores]
    return [r[0] for r in rows], np.array([r[1] for r in rows]), np.array([r[2] for r in rows])


def qwk(P, M):
    return cohen_kappa_score(np.round(P / 10).astype(int), np.clip(np.round(M / 10), 0, 10).astype(int),
                             weights="quadratic", labels=list(range(11)))


CI_RNG = np.random.default_rng(0)  # one generator for the whole table, drawn in the order of CI_ORDER (as in pooled_all.py)
CI_ORDER = ["Llama 3B", "Llama 3B +check", "Llama 8B", "Llama 8B +check", "Qwen 7B", "Qwen 7B +check",
            "1B rubric", "1B rubric +check"]


def spearman_ci(P, M):
    boot = [spearmanr(P[i], M[i])[0] for i in (CI_RNG.integers(0, len(P), len(P)) for _ in range(2000))]
    return np.percentile(boot, [2.5, 97.5])


def load_run(name):
    ps, P, M = percent_scores(RESULTS / f"{name}.jsonl")
    return {"papers": ps, "P": P, "M": M, "exam": np.array([p["exam"] for p in ps]), "id": [p["id"] for p in ps]}


runs = {}
for label, base in JUDGES.items():
    runs[label] = load_run(base)
    runs[label + " +check"] = load_run(base + "_numcheck")
runs["1B rubric"] = load_run(RUBRIC)
runs["1B rubric +check"] = load_run(RUBRIC + "_numcheck")
order = ["1B rubric", "1B rubric +check", "Llama 3B", "Llama 3B +check", "Llama 8B", "Llama 8B +check",
         "Qwen 7B", "Qwen 7B +check"]

print("\n== Table: main results (150 answers; 1B rubric 145) ==")
print(f"{'grader':20s} {'n':>4s} {'Spearman [95% CI]':>22s} {'QWK':>5s} {'MAE':>5s} {'Weak':>5s} {'Mean':>5s}")
cis = {name: spearman_ci(runs[name]["P"], runs[name]["M"]) for name in CI_ORDER}
for name in order:
    r = runs[name]
    P, M = r["P"], r["M"]
    lo, hi = cis[name]
    weak = P < 50
    print(f"{name:20s} {len(P):4d} {spearmanr(P, M)[0]:8.2f} [{lo:.2f}, {hi:.2f}] {qwk(P, M):5.2f} "
          f"{np.mean(abs(P - M)):5.1f} {M[weak].mean():5.1f} {M.mean():5.1f}   (instructor: weak {P[weak].mean():.1f}, mean {P.mean():.1f})")

print("\n== Table: Spearman per exam set, without (--) and with (+) the numeric check ==")
print(f"{'set (n)':24s}" + "".join(f"{lab + ' --':>12s}{lab + ' +':>12s}" for lab in JUDGES))
for e in SETS:
    n = int((runs["Llama 8B"]["exam"] == e).sum())
    line = f"{e + ' (' + str(n) + ')':24s}"
    for lab in JUDGES:
        for suffix in ("", " +check"):
            r = runs[lab + suffix]
            m = r["exam"] == e
            line += f"{spearmanr(r['P'][m], r['M'][m])[0]:12.2f}"
    print(line)
print(f"{'All (150)':24s}" + "".join(f"{spearmanr(runs[l + s]['P'], runs[l + s]['M'])[0]:12.2f}"
                                    for l in JUDGES for s in ("", " +check")))

print("\n== Table: per set, with the check (Spearman, QWK, MAE) ==")
for lab in ("Llama 8B", "Qwen 7B"):
    r = runs[lab + " +check"]
    print(lab)
    for e in SETS + ["all"]:
        m = np.ones(len(r["P"]), bool) if e == "all" else r["exam"] == e
        print(f"  {e:10s} n={m.sum():3d}  rho {spearmanr(r['P'][m], r['M'][m])[0]:.2f}  QWK {qwk(r['P'][m], r['M'][m]):.2f}  "
              f"MAE {np.mean(abs(r['P'][m] - r['M'][m])):.1f}")

print("\n== Table: exam data (answers, parts, max points, instructor mean and SD in %, weak answers) ==")
for e in SETS:
    group = [p for p in papers if p["exam"] == e]
    perc = np.array([100 * p["professor_score"] / questions[p["question"]].get("max_points", 10) for p in group])
    parts = sum(len(p["parts"]) for p in group)
    mx = sorted({questions[p["question"]].get("max_points", 10) for p in group})
    print(f"  {e:10s} answers {len(group):3d} parts {parts:3d} max {mx} mean {perc.mean():.1f} SD {perc.std():.1f} weak {int((perc < 50).sum())}")
print(f"  all        answers {len(papers)} parts {sum(len(p['parts']) for p in papers)}")

print("\n== Paired bootstrap of Spearman differences (2000 resamples, seed 0; same resampled answers) ==")


def paired(a, b, label):
    A, B = runs[a], runs[b]
    assert A["id"] == B["id"]
    rng = np.random.default_rng(0)
    P = A["P"]
    diffs = [spearmanr(P[i], B["M"][i])[0] - spearmanr(P[i], A["M"][i])[0]
             for i in (rng.integers(0, len(P), len(P)) for _ in range(2000))]
    point = spearmanr(P, B["M"])[0] - spearmanr(P, A["M"])[0]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"  {label:48s} {point:+.2f}  [{lo:+.3f}, {hi:+.3f}]")


paired("Llama 3B +check", "Llama 8B +check", "8B minus 3B, with check")
paired("Llama 8B", "Qwen 7B", "Qwen minus 8B, without check")
paired("Llama 8B +check", "Qwen 7B +check", "Qwen minus 8B, with check")
paired("Llama 3B +check", "Qwen 7B +check", "Qwen minus 3B, with check")
for lab in JUDGES:
    paired(lab, lab + " +check", f"{lab}: check minus no check")

print("\n== Leniency (with the check unless stated) ==")
for name in ("Llama 8B +check", "Qwen 7B", "Qwen 7B +check"):
    r = runs[name]
    P, M = r["P"], r["M"]
    strong, weak = P >= 80, P < 50
    print(f"  {name:16s} mean {M.mean():.1f}  weak {M[weak].mean():.1f}  strong (n={strong.sum()}) judge {M[strong].mean():.1f} "
          f"vs instructor {P[strong].mean():.1f}  >10 above {100 * np.mean(M - P > 10):.1f}%  >10 below {100 * np.mean(P - M > 10):.1f}%")

print("\n== Median seconds per graded part ==")
for lab, base in JUDGES.items():
    secs = [json.loads(l).get("seconds") for l in (RESULTS / f"{base}.jsonl").read_text(encoding="utf-8").splitlines()]
    print(f"  {lab:10s} {np.median([s for s in secs if s]):.0f} s")

print("\n== Table: criterion ablation, with the check (Spearman, QWK, MAE, weak) ==")
for lab, base in JUDGES.items():
    for crit in ("mean", "correctness", "completeness", "relevance"):
        rows = []
        for line in (RESULTS / f"{base}_numcheck.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if crit != "mean" and r.get("part_score") is not None and r.get("run1") and not r.get("empty"):
                r["part_score"] = r.get("numcheck", {}).get("factor", 1.0) * (r["run1"][crit] + r["run2"][crit]) / 10
                r.pop("part_run1", None)
                r.pop("part_run2", None)
            rows.append(r)
        path = tmp / f"{base}_{crit}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        _, P, M = percent_scores(path)
        weak = P < 50
        print(f"  {lab:10s} {crit:13s} Spearman {spearmanr(P, M)[0]:.2f}  QWK {qwk(P, M):.2f}  MAE {np.mean(abs(P - M)):.1f}  weak {M[weak].mean():.1f}")

print("\n== Mohler (300 answers, seed 42) ==")
for name in ("bootstrap_ci.json", "length_bias.json"):
    path = RESULTS.parent / name
    if path.exists():
        print(f"  {name}: run  python benchmark/instructor_exam/{name.replace('.json', '.py')}  to regenerate")
