"""
Number check: a fix for judge leniency on calculation parts.

Problem seen on the instructor papers: the judges give high marks to answers whose method looks right but
whose numbers are wrong (gradient descent: professor 5.3/10, 8b judge 8.5/10).

Rule (fixed on 2026-12-05, before the next batch of papers is graded; nothing below is tuned per set):
  1. Key numbers of a part = the numbers in its reference answer that do not appear in the question text
     (the values a student has to compute, not the given data).
  2. A key number is matched if the student's answer contains a number equal to it at the student's
     precision (0.59 matches 0.5875, 0.865 does not match 0.875), or within 1% of it.
  3. If the part has key numbers, part score = grader score x (0.5 + 0.5 x matched fraction):
     all numbers right -> unchanged, none right -> half, the same half credit the professor gives with (-1).
     Parts with no key numbers (pure explanation) are unchanged.
The check needs no model call: it is applied to the stored part scores of every grader in the same way.
Output: <run>_numcheck.jsonl next to each run, same format, so grade_exam's scoring works on it.

Run from the project root:
  python benchmark/instructor_exam/number_check.py
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from grade_exam import RESULTS, load, split_question  # noqa: E402

NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?")
FLOOR = 0.5


def numbers(text: str) -> list[tuple[float, int]]:
    """(value, decimals) for every number in text; a fraction a/b also gives its value a/b."""
    out = []
    for token in NUM.findall(text.replace(",", " ")):
        if "/" in token:
            a, b = token.split("/")
            out += numbers(a) + numbers(b)
            if float(b):
                out.append((float(a) / float(b), 6))
        else:
            out.append((float(token), len(token.split(".")[1]) if "." in token else 0))
    return out


def key_numbers(reference: str, question: str) -> list[float]:
    given = {round(v, 6) for v, _ in numbers(question)}
    keys = []
    for value, _ in numbers(reference):
        if round(value, 6) not in given and round(value, 6) not in {round(k, 6) for k in keys}:
            keys.append(value)
    return keys


def matched(key: float, student: list[tuple[float, int]]) -> bool:
    for value, decimals in student:
        if abs(value - key) <= 0.5 * 10 ** -decimals + 1e-9 or abs(value - key) <= 0.01 * abs(key):
            return True
    return False


def factor(reference: str, question: str, answer: str) -> tuple[float, int, int]:
    keys = key_numbers(reference, question)
    if not keys:
        return 1.0, 0, 0
    found = sum(matched(k, numbers(answer)) for k in keys)
    return FLOOR + (1 - FLOOR) * found / len(keys), found, len(keys)


def main() -> int:
    questions, papers = load()
    by_id = {p["id"]: p for p in papers}
    split = {n: split_question(q["text"]) for n, q in questions.items() if q.get("mode") != "whole"}
    for path in sorted([*RESULTS.glob("judge_*_ds.jsonl"), *RESULTS.glob("rubric_*_v2.jsonl")]):
        out = path.with_name(path.stem + "_numcheck.jsonl")
        rows, changed = [], 0
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            paper = by_id.get(row["id"])
            if paper and row.get("part_score") is not None and not row.get("empty"):
                q = questions[paper["question"]]
                text = q["text"] if row["part"] == "all" else split[paper["question"]][0] + " " + \
                    split[paper["question"]][1][row["part"]]
                f, found, total = factor(q["reference"][row["part"]], text, paper["parts"][row["part"]])
                row["numcheck"] = {"factor": round(f, 3), "found": found, "keys": total}
                for key in ("part_score", "part_run1", "part_run2"):
                    if row.get(key) is not None:
                        row[key] = row[key] * f
                changed += f < 1
            rows.append(row)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{out.name}: {len(rows)} rows, {changed} parts lowered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
