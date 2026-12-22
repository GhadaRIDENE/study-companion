"""
Benchmark v2: the same questions without explicit course references
("according to Lecture 2", "in the course", ...). Only the question text changes;
ids, gold answers and gold slides stay the same. v1 is kept in benchmark/v1/.

Run from the project root:  python benchmark/v2_rewrite.py
then rebuild:               python benchmark/build_benchmark.py
"""

import json
from pathlib import Path

PARTS = Path(__file__).resolve().parent / "parts"

REWRITE = {
    "L1-03": "List the steps of the data science life cycle.",
    "L1-07": "How is data described in terms of examples and features?",
    "L1-12": "How much data do we need for a data science task?",
    "L1-14": "Why do missing values occur and how can they be handled?",
    "L2-03": "Are machine learning and statistics processes or science fields?",
    "L2-08": "What strategies can be used to deal with outliers?",
    "L2-13": "For the values 2, 4, 6, 8, compute the mean and the population variance.",
    "L3-07": "List the properties of covariance.",
    "L3-13": "How can a single outlier affect the correlation coefficient? Give an example.",
    "L4-01": "How do image processing, computer graphics, and visualization differ?",
    "L4-03": "When should data be visualized?",
    "L4-14": "Name linear and non-linear feature extraction methods.",
    "L5-26": "A point has mean intra-cluster distance a = 2 and mean distance to the nearest other cluster b = 5. Compute its silhouette value and interpret it.",
    "L7-02": "What is the general goal of supervised learning?",
    "L7-03": "How is a prediction made in classification using a probabilistic formulation? Give example tasks.",
    "L7-18": "How should the regularization strength be chosen?",
    "TM1-05": "What is data mining in the context of text mining?",
    "MH-01": "What different strategies exist for handling missing values, and what weaknesses do the imputation approaches have?",
    "MH-02": "Which statistics and methods are sensitive to outliers, and which are robust or reduce their effect?",
    "MH-04": "Which distance functions are shared by clustering and distance-based classifiers, and why is the distance choice important in both?",
    "MH-06": "How is overfitting described in the context of decision trees, polynomial regression, and the bias-variance trade-off?",
    "MH-07": "BIC and AIC are used in two different contexts. What are they used for in each?",
    "MH-08": "How does having too many features cause problems, from the curse of dimensionality to classifiers?",
    "MH-10": "Where is the variance-covariance matrix used, and what is it used for in each case?",
    "MH-11": "Where does dividing by N-1 instead of N appear, and why?",
    "MH-12": "Compare the data mining steps with the KDD process steps. What do they have in common?",
    "MH-13": "Which normalization methods are used both in data preparation and in regression, and what extra advice is given about normalizing data for regularized models?",
    "MH-15": "How are precision, recall and F1 explained for classifiers in general and for text classification?",
    "MH-16": "How is cross-validation used to choose or check a model?",
    "MH-19": "Which distance functions are used for comparing data, and why is cosine similarity preferred over Euclidean distance for documents?",
    "MH-24": "How is the correlation between two variables measured, and how does PCA use correlations?",
    "MH-25": "How are histograms used to describe data?",
    "MH-27": "Why is regularization recommended, both in regression and in text classification?",
    "MH-28": "How should you choose between a simple and a complex model?",
    "MH-30": "What is a document-term matrix, and how is it used in text mining?",
}


def main() -> int:
    changed = 0
    for path in sorted(PARTS.glob("*.jsonl")):
        lines = path.read_text(encoding="utf-8").splitlines()
        out = []
        for line in lines:
            if not line.strip():
                out.append(line)
                continue
            item = json.loads(line)
            if item["id"] in REWRITE and item["question"] != REWRITE[item["id"]]:
                item["question"] = REWRITE[item["id"]]
                changed += 1
            out.append(json.dumps(item, ensure_ascii=False))
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{changed} questions rewritten (expected {len(REWRITE)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
