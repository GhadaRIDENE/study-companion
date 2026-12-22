"""
RQ3 ablation: does retrieval improve answer quality over the model's own knowledge?

Every answerable benchmark question is answered twice by the same local model:
  rag   the app's tutor (hybrid search on the frozen eval__minilm collection, distance gate)
  none  the same model with no sources (parametric knowledge only)
Both answers are scored against the gold answer by the LLM judge used for exam grading
(mean of correctness, completeness, relevance; 2 runs), with and without the number check.
A second measure needs no model: the share of the question's key points found in the answer
(a point counts if at least 60% of its content words appear). Answer length is reported too,
because a longer answer can cover more points by chance.
A refusal scores 0. Citation labels are removed before judging, so the judge cannot
tell the two conditions apart by their format.

Progress is saved after every step; an interrupted run resumes where it stopped.

Run from the project root:
  python benchmark/rag_ablation.py --llm llama3.2:1b
  python benchmark/rag_ablation.py --llm llama3.2:1b --limit 3     # smoke test
"""

import argparse
import contextlib
import ctypes
import io
import json
import re
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT / "benchmark", ROOT / "benchmark" / "external", ROOT / "benchmark" / "instructor_exam"):
    sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402

import agents.tutor as tutor  # noqa: E402
from mohler_grader import load_mohler, sample_answers  # noqa: E402
from mohler_judge import CRITERIA, RUN_SEEDS, build_prompt, judge, pick_examples  # noqa: E402
from number_check import factor  # noqa: E402
from run_eval import REFUSAL_PATTERN  # noqa: E402

OUT = ROOT / "benchmark" / "results" / "ablation"
COLLECTION, EMBEDDING = "eval__minilm", "minilm"
CONDITIONS = ("rag", "none")


def ask_without_retrieval(question: str, llm: str) -> str:
    """Same length handling and generation settings as the tutor, but no sources."""
    sentences = tutor._requested_sentence_count(question)
    length = (f"Write exactly {sentences} complete sentence{'s' if sentences != 1 else ''}."
              if sentences is not None else "Use only as many complete sentences as the question needs.")
    math = ("- Use valid Markdown and LaTeX for formulas.\n"
            if sentences is None and tutor._MATH_CUES.search(question) else "")
    prompt = f"""You are a tutor for an Introduction to Data Science course.
Answer the question from your own knowledge. If you do not know the answer, reply: "I don't know."

Rules:
- {length}
- No headings, bullet points, preamble, or sources list.
- Do not repeat yourself. Stop after answering.
{math}
Question: {question}
"""
    answer = tutor._ollama_generate(prompt, tutor._output_token_budget(question, sentences), llm_model=llm)
    return tutor._trim_to_sentences(answer, sentences) if sentences is not None else answer


def ask_with_retrieval(question: str, llm: str) -> str:
    with contextlib.redirect_stdout(io.StringIO()):
        return tutor.answer_question(question, k=4, strict=True, model_key=EMBEDDING,
                                     collection=COLLECTION, llm_model=llm)["answer"]


def load_rows(path: Path) -> dict:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {(row["id"], row["condition"]): row for row in rows if not row.get("error")}


def save(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def unload(llm: str) -> None:
    """Free the answering model before the judge is loaded (the laptop has little free memory)."""
    body = json.dumps({"model": llm, "keep_alive": 0}).encode("utf-8")
    with urlopen(Request(tutor.OLLAMA_URL, data=body, headers={"Content-Type": "application/json"}), timeout=60):
        pass


def bootstrap(diff: np.ndarray) -> list[float]:
    rng = np.random.default_rng(42)
    means = rng.choice(diff, size=(10000, len(diff))).mean(axis=1)
    return [round(float(v) * 100, 1) for v in np.percentile(means, [2.5, 97.5])]


def add_text_measures(items: list[dict], answers: dict, scores: dict) -> None:
    for item in items:
        for condition in CONDITIONS:
            key = (item["id"], condition)
            if key not in scores or key not in answers:
                continue
            text = re.sub(r"\s*\[\d+\]", "", answers[key]["answer"])
            points = item["key_points"]
            found = [not scores[key]["refused"] and tutor._covered(point, text, 0.6) for point in points]
            scores[key]["key_points"] = sum(found) / len(points)
            scores[key]["words"] = len(text.split())


def summarise(items: list[dict], scores: dict) -> dict:
    """Paired comparison on the questions scored in both conditions, in points out of 100."""
    out = {}
    groups = {"all": items,
              "single_source": [i for i in items if i["type"] != "multi_hop"],
              "multi_hop": [i for i in items if i["type"] == "multi_hop"],
              "both_answered": [i for i in items if all(
                  not scores.get((i["id"], c), {}).get("refused", True) for c in CONDITIONS)]}
    for name, group in groups.items():
        group = [i for i in group if all((i["id"], c) in scores for c in CONDITIONS)]
        if not group:
            continue
        block = {"n": len(group)}
        for key in ("score", "score_check", "key_points"):
            values = {c: np.array([scores[(i["id"], c)][key] for i in group]) for c in CONDITIONS}
            diff = values["rag"] - values["none"]
            block[key] = {"rag": round(float(values["rag"].mean()) * 100, 1),
                          "none": round(float(values["none"].mean()) * 100, 1),
                          "difference": round(float(diff.mean()) * 100, 1), "ci95": bootstrap(diff),
                          "rag_wins": int((diff > 0).sum()), "none_wins": int((diff < 0).sum())}
        block["refusal_rate"] = {c: round(100 * float(np.mean([scores[(i["id"], c)]["refused"] for i in group])), 1)
                                 for c in CONDITIONS}
        block["mean_words"] = {c: round(float(np.mean([scores[(i["id"], c)]["words"] for i in group])))
                               for c in CONDITIONS}
        out[name] = block
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", default="llama3.2:1b", help="answering model")
    parser.add_argument("--judge", default="llama3.2:3b")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if sys.platform == "win32":  # keep the laptop awake while this process runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    tutor.RETRIEVAL_MODE = "hybrid"

    lines = (ROOT / "benchmark" / "course_questions.jsonl").read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines if line.strip()]
    items = [item for item in items if item["answerable"]][: args.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    name = args.llm.replace(":", "-")
    answers_path, scores_path = OUT / f"answers_{name}.jsonl", OUT / f"scores_{name}.jsonl"

    answers = load_rows(answers_path)
    jobs = [(item, c) for item in items for c in CONDITIONS if (item["id"], c) not in answers]
    started = time.perf_counter()
    for count, (item, condition) in enumerate(jobs, 1):
        ask = ask_with_retrieval if condition == "rag" else ask_without_retrieval
        row = {"id": item["id"], "condition": condition}
        t0 = time.perf_counter()
        try:
            row["answer"] = ask(item["question"], args.llm)
            answers[(item["id"], condition)] = row
        except Exception as exc:
            row["error"] = str(exc)[:200]
        row["seconds"] = round(time.perf_counter() - t0, 1)
        save(answers_path, row)
        eta = (time.perf_counter() - started) / count * (len(jobs) - count) / 60
        print(f"[answers {args.llm}] {count}/{len(jobs)} eta {eta:.0f} min {row.get('error', '')}", flush=True)
    unload(args.llm)

    # same three Mohler examples as the exam grader
    df = load_mohler()
    examples = pick_examples(df, set(sample_answers(df, 300, 42)["id"]), 42)
    scores = load_rows(scores_path)
    jobs = [(item, c) for item in items for c in CONDITIONS
            if (item["id"], c) in answers and (item["id"], c) not in scores]
    started = time.perf_counter()
    for count, (item, condition) in enumerate(jobs, 1):
        answer = re.sub(r"\s*\[\d+\]", "", answers[(item["id"], condition)]["answer"]).strip()
        refused = not answer or bool(REFUSAL_PATTERN.search(answer))
        row = {"id": item["id"], "condition": condition, "refused": refused, "score": 0.0, "score_check": 0.0}
        try:
            if not refused:
                prompt = build_prompt(examples, item["question"], item["gold_answer"], answer)
                runs = [judge(prompt, args.judge, seed) for seed in RUN_SEEDS]
                score = sum(sum(run.values()) for run in runs) / (len(runs) * len(CRITERIA) * 5)
                row.update({"runs": runs, "score": score,
                            "score_check": score * factor(item["gold_answer"], item["question"], answer)[0]})
            scores[(item["id"], condition)] = row
        except Exception as exc:
            row["error"] = str(exc)[:200]
        save(scores_path, row)
        eta = (time.perf_counter() - started) / count * (len(jobs) - count) / 60
        print(f"[judge {args.llm}] {count}/{len(jobs)} eta {eta:.0f} min {row.get('error', '')}", flush=True)

    add_text_measures(items, answers, scores)
    summary = {"llm": args.llm, "judge": args.judge, "collection": COLLECTION, "questions": len(items),
               "results": summarise(items, scores)}
    (OUT / f"summary_{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
