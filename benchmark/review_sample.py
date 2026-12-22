"""
Expert review of the course benchmark (supervisor's request, 2026-12-07): the course instructor checks a sample of
about 50 benchmark questions and confirms that the question, expected answer and slide reference are correct.

Sample: 50 of the in-scope questions (the ones with a gold answer from the slides), drawn at random with seed 42,
stratified by lecture file so every lecture is represented in proportion to its size (largest-remainder rounding).
Out-of-scope and near-miss questions (expected behaviour = refuse) are not sampled: there is no course fact to check.

Outputs:
  benchmark/review_sample_50.json              the sampled ids (kept for the paper; the instructor's verdicts go here)
  reports/Benchmark_review_50_questions.docx   the sheet sent to the instructor
Run from the project root (needs python-docx):  python benchmark/review_sample.py
"""
import json
import random
from collections import defaultdict
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent.parent
N, SEED = 50, 42


def lecture(q: dict) -> str:
    return q["gold_sources"][0]["file"] if q["gold_sources"] else "none"


def main() -> int:
    rows = [json.loads(l) for l in (ROOT / "benchmark/course_questions.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    pool = [q for q in rows if q["category"] == "in_scope"]
    groups = defaultdict(list)
    for q in pool:
        groups[lecture(q)].append(q)
    exact = {k: N * len(v) / len(pool) for k, v in groups.items()}
    take = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - take[k], reverse=True)[:N - sum(take.values())]:
        take[k] += 1
    rng = random.Random(SEED)
    sample = []
    for k in sorted(groups):
        sample += rng.sample(groups[k], take[k])
    sample.sort(key=lambda q: q["id"])

    (ROOT / "benchmark/review_sample_50.json").write_text(json.dumps(
        {"seed": SEED, "pool": len(pool), "per_lecture": take,
         "items": [{"id": q["id"], "verdict": None, "comment": None} for q in sample]}, indent=2), encoding="utf-8")

    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(1.5))
    doc.styles["Normal"].font.size = Pt(9.5)
    doc.add_heading("Course benchmark: expert check of 50 questions", 1)
    doc.add_paragraph(
        f"Our evaluation benchmark has {len(pool)} questions about the course content. These 50 were chosen at "
        "random, spread over all lectures. For each one, please check that the question makes sense, that the "
        "expected answer is correct and complete for the course, and that the slide reference is right. "
        "Mark Yes or No, and write a short correction in the comment column if something is wrong.")
    table = doc.add_table(rows=1, cols=6)
    table.style = "Table Grid"
    for cell, title in zip(table.rows[0].cells, ["#", "Question", "Expected answer", "Slides", "Correct?", "Comment"]):
        cell.text = title
        cell.paragraphs[0].runs[0].bold = True
    for i, q in enumerate(sample, 1):
        src = "; ".join(f"{s['file'].replace('.pdf', '')}, slide {', '.join(map(str, s['slides']))}"
                        for s in q["gold_sources"])
        for cell, text in zip(table.add_row().cells,
                              [f"{i}\n{q['id']}", q["question"], q["gold_answer"], src, "☐ Yes\n☐ No", ""]):
            cell.text = text
    for row in table.rows:
        for cell, width in zip(row.cells, [1.6, 5.5, 9.5, 3.0, 1.8, 5.0]):
            cell.width = Cm(width)
    doc.add_paragraph()
    doc.add_paragraph("Reviewed by: ____________________        Date: ____________")
    out = ROOT / "reports/Benchmark_review_50_questions.docx"
    doc.save(out)
    print(f"pool {len(pool)}, per lecture {take}, saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
