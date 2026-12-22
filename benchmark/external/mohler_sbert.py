"""Sentence-BERT similarity baseline on Mohler (supervisor's request, 2026-12-04).
Score = cosine similarity between the student answer and the instructor (model) answer.
Same 300 answers (seed 42) as the other graders. Cosine is not on the 0-5 scale, so for QWK/MAE
it is mapped to 0-5 with a linear fit learned in 5-fold cross-validation (no answer maps itself).
Spearman/Pearson use the raw cosine. Run: python benchmark/external/mohler_sbert.py"""
import json
import sys
from pathlib import Path

try:  # trust the Windows certificate store (model download behind an HTTPS-inspecting antivirus), as config.py does
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sentence_transformers import SentenceTransformer
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mohler_grader import RESULTS, load_mohler, sample_answers  # noqa: E402

MODELS = ["sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-mpnet-base-v2"]
levels = lambda x: np.rint(np.clip(np.asarray(x), 0, 5) / 5 * 4).astype(int)  # noqa: E731  same 5 levels as the judges


def scores_for(name, answers):
    model = SentenceTransformer(name, device="cpu")
    a = model.encode(answers["student_answer"].tolist(), normalize_embeddings=True, batch_size=32)
    b = model.encode(answers["instructor_answer"].tolist(), normalize_embeddings=True, batch_size=32)
    return np.sum(a * b, axis=1)


def evaluate(cos, human):
    mapped = np.empty_like(cos)
    for train, test in KFold(5, shuffle=True, random_state=42).split(cos):
        slope, intercept = np.polyfit(cos[train], human[train], 1)
        mapped[test] = np.clip(intercept + slope * cos[test], 0, 5)
    return {"spearman": round(float(spearmanr(human, cos).statistic), 3),
            "pearson": round(float(pearsonr(human, cos).statistic), 3),
            "qwk_cv_linear": round(float(cohen_kappa_score(levels(human), levels(mapped), weights="quadratic")), 3),
            "mae_cv_linear": round(float(np.mean(np.abs(mapped - human))), 3),
            "qwk_cosine_x5": round(float(cohen_kappa_score(levels(human), levels(cos * 5), weights="quadratic")), 3),
            "mae_cosine_x5": round(float(np.mean(np.abs(np.clip(cos * 5, 0, 5) - human))), 3),
            "mean_cosine": round(float(cos.mean()), 3)}


def main():
    answers = sample_answers(load_mohler(), 300, 42).reset_index(drop=True)
    human = answers["human"].to_numpy(float)
    summary = {"dataset": "Mohler 300 (seed 42)", "answers": len(answers),
               "mae_constant_baseline": round(float(np.mean(np.abs(human - human.mean()))), 3), "models": {}}
    rows = {"id": answers["id"].tolist(), "human": human.tolist()}
    for name in MODELS:
        cos = scores_for(name, answers)
        rows[name] = [round(float(c), 4) for c in cos]
        summary["models"][name] = evaluate(cos, human)
        # same 299 answers as the 8b judge (one judge time-out)
        judged = {json.loads(l)["id"] for l in (RESULTS / "judge_llama3-8b_300_seed42.jsonl").read_text(encoding="utf-8").splitlines()
                  if json.loads(l).get("score") is not None}
        keep = answers["id"].isin(judged).to_numpy()
        summary["models"][name]["on_299_judged"] = evaluate(cos[keep], human[keep])
    (RESULTS / "sbert_baseline_300_seed42.json").write_text(json.dumps(rows), encoding="utf-8")
    (RESULTS / "sbert_baseline_300_seed42.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
