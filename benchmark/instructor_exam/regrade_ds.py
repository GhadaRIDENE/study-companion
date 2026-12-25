"""
Regrade the instructor exam answers with the judge prompt worded for data science.

Changes against the first runs: "computer science course" -> "data science course", and the three
Mohler examples are replaced by three data science examples whose reference answers follow the lecture
slides. Their student answers and scores were written with an AI assistant, so the label no longer
says they were scored by teachers.
Same models, seeds, temperature and number check.
Results go to benchmark/results/instructor_exam_ds/; the first runs are not modified.
The 1B rubric baseline does not use this prompt, so its files are copied unchanged.
An interrupted run resumes where it stopped.

Run from the project root:
  python benchmark/instructor_exam/regrade_ds.py            # 3B, then 8B
  python benchmark/instructor_exam/regrade_ds.py --models qwen2.5:7b   # one named model (other family, similar size)
  python benchmark/instructor_exam/regrade_ds.py --check    # show the prompt and job count, no model calls
"""

import ctypes
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for folder in (ROOT, HERE, ROOT / "benchmark" / "external"):
    sys.path.insert(0, str(folder))

import grade_exam  # noqa: E402
import mohler_judge  # noqa: E402
import number_check  # noqa: E402
import pooled_all  # noqa: E402

# reference answers: Lecture 7 slides 54-55, Lecture 2 slides 37-42, Lecture 6 slide 11
NEW_EXAMPLES = [
    {"question": "What is overfitting?",
     "reference": "The model is trained too well to the training data but performs badly on test data.",
     "student": "When a model memorises the training set and its noise, and then does badly on data it has not seen.",
     "score": 5},
    {"question": "Compute the mean and the median of the values 2, 3, 3, 10, 12.",
     "reference": "Mean = (2 + 3 + 3 + 10 + 12) / 5 = 6. The data are sorted from lowest to highest and N = 5 is "
                  "odd, so the median is the 3rd value: 3.",
     "student": "The mean is the sum divided by the count, so 30 / 5 = 5. The median is the middle value, which is 10.",
     "score": 2},
    {"question": "What is the last of the five steps of supervised learning?",
     "reference": "Evaluate the accuracy of your algorithm and apply it on a separate test set.",
     "student": "The last step is to train the algorithm on the test set until its accuracy is as high as possible.",
     "score": 0},
]

OLD = grade_exam.RESULTS
NEW = ROOT / "benchmark" / "results" / "instructor_exam_ds"
MODELS = ("llama3.2:3b", "llama3:8b", "qwen2.5:7b", "qwen2.5:3b")  # default run: 3B, then 8B; qwen2.5:7b with --models

assert mohler_judge.INSTRUCTIONS.count("computer science course") == 1
mohler_judge.INSTRUCTIONS = mohler_judge.INSTRUCTIONS.replace("computer science course", "data science course")

mohler_judge.pick_examples = lambda *args, **kwargs: NEW_EXAMPLES
build_original = mohler_judge.build_prompt
OLD_LABEL = "Examples (scored by human teachers):"


def build_prompt(*args, **kwargs) -> str:
    prompt = build_original(*args, **kwargs)
    assert OLD_LABEL in prompt
    return prompt.replace(OLD_LABEL, "Examples:")


mohler_judge.build_prompt = build_prompt

load_all = grade_exam.load


def load_without_quiz():
    """Only the answers used in the results: quiz 1 and answers without an instructor mark are skipped."""
    questions, papers = load_all()
    return questions, [p for p in papers if p["exam"] != "quiz1" and p.get("professor_score") is not None]


grade_exam.load = load_without_quiz
grade_exam.RESULTS = NEW


def apply_number_check(path: Path) -> None:
    questions, papers = load_without_quiz()
    by_id = {p["id"]: p for p in papers}
    rows = []
    for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        paper = by_id[row["id"]]
        if row.get("part_score") is not None and not row.get("empty"):
            question = questions[paper["question"]]
            text = question["text"]
            if row["part"] != "all":
                context, parts = grade_exam.split_question(text)
                text = context + " " + parts[row["part"]]
            f, found, total = number_check.factor(question["reference"][row["part"]], text, paper["parts"][row["part"]])
            row["numcheck"] = {"factor": round(f, 3), "found": found, "keys": total}
            for key in ("part_score", "part_run1", "part_run2"):
                if row.get(key) is not None:
                    row[key] *= f
        rows.append(row)
    path.with_name(path.stem + "_numcheck.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> int:
    questions, papers = load_without_quiz()
    if "--check" in sys.argv:
        print(mohler_judge.build_prompt(NEW_EXAMPLES, "<question>", "<reference answer>", "<student answer>"))
        print(len(papers), "answers,", sum(len(p["parts"]) for p in papers), "parts per model")
        return 0
    if sys.platform == "win32":  # keep the laptop awake while this process runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    NEW.mkdir(parents=True, exist_ok=True)
    for name in ("rubric_llama3.2-1b_v2.jsonl", "rubric_llama3.2-1b_v2_numcheck.jsonl"):
        shutil.copy(OLD / name, NEW / name)
    chosen = MODELS[:2]
    if "--models" in sys.argv:
        chosen = tuple(sys.argv[sys.argv.index("--models") + 1].split(","))
    for llm in chosen:
        grade_exam.run("judge", llm, "ds")
        path = grade_exam.run("judge", llm, "ds")  # second pass retries any failed part
        apply_number_check(path)
        runs = []  # every model graded so far, so a later run does not drop the earlier ones from the table
        for name in MODELS:
            stem = f"judge_{name.replace(':', '-')}_ds"
            if (NEW / f"{stem}_numcheck.jsonl").exists():
                runs += [stem, stem + "_numcheck"]
        pooled_all.RESULTS = NEW
        pooled_all.RUNS = runs + ["rubric_llama3.2-1b_v2", "rubric_llama3.2-1b_v2_numcheck"]
        pooled_all.main()  # prints the pooled table and writes pooled_all.json in the new folder
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
