"""Paired bootstrap tests for the differences reported in the paper (no model calls).

Each resample draws the 150 course answers with replacement (2,000 resamples, seed 0) and computes the
difference in Spearman correlation with the instructor between two graders on the same answers.
Reports the observed difference and its 95% interval.

Run from the project root:  python benchmark/instructor_exam/paired_bootstrap.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade_exam import ROOT, WEIGHTS, load, paper_scores  # noqa: E402

RESULTS = ROOT / "benchmark" / "results" / "instructor_exam_ds"
PAIRS = [
    ("judge_llama3-8b_ds_numcheck", "judge_llama3.2-3b_ds_numcheck"),  # model size (Llama 8B vs 3B)
    ("judge_llama3-8b_ds", "judge_llama3.2-3b_ds"),
    ("judge_qwen2.5-7b_ds", "judge_qwen2.5-3b_ds"),                    # model size (Qwen 7B vs 3B)
    ("judge_qwen2.5-7b_ds_numcheck", "judge_qwen2.5-3b_ds_numcheck"),
    ("judge_qwen2.5-3b_ds", "judge_llama3.2-3b_ds"),                    # model family at 3B
    ("judge_qwen2.5-3b_ds_numcheck", "judge_llama3.2-3b_ds_numcheck"),
    ("judge_qwen2.5-7b_ds", "judge_llama3-8b_ds"),                      # model family at 7-8B
    ("judge_qwen2.5-7b_ds_numcheck", "judge_llama3-8b_ds_numcheck"),
    ("judge_qwen2.5-7b_ds_numcheck", "judge_llama3.2-3b_ds_numcheck"),
    ("judge_llama3.2-3b_ds_numcheck", "judge_llama3.2-3b_ds"),          # effect of the numeric check
    ("judge_llama3-8b_ds_numcheck", "judge_llama3-8b_ds"),
    ("judge_qwen2.5-3b_ds_numcheck", "judge_qwen2.5-3b_ds"),
    ("judge_qwen2.5-7b_ds_numcheck", "judge_qwen2.5-7b_ds"),
]


def percent_scores(run, papers, questions):
    scores = paper_scores(RESULTS / f"{run}.jsonl", papers, WEIGHTS["prof"], questions)
    out = {}
    for p in papers:
        if p["id"] in scores:
            top = questions[p["question"]].get("max_points", 10)
            out[p["id"]] = (100 * p["professor_score"] / top, 100 * scores[p["id"]]["score"] / top)
    return out


def main() -> int:
    questions, papers = load()
    papers = [p for p in papers if p.get("professor_score") is not None]
    cache = {}
    for a, b in PAIRS:
        for run in (a, b):
            if run not in cache:
                cache[run] = percent_scores(run, papers, questions)
        ids = sorted(set(cache[a]) & set(cache[b]))
        human = np.array([cache[a][i][0] for i in ids])
        sa = np.array([cache[a][i][1] for i in ids])
        sb = np.array([cache[b][i][1] for i in ids])
        observed = spearmanr(human, sa)[0] - spearmanr(human, sb)[0]
        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(2000):
            i = rng.integers(0, len(ids), len(ids))
            diffs.append(spearmanr(human[i], sa[i])[0] - spearmanr(human[i], sb[i])[0])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print(f"{a:30s} - {b:30s}  n={len(ids)}  {observed:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
