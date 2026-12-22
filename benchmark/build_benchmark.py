"""
Merge benchmark/parts/*.jsonl into benchmark/course_questions.jsonl and validate it.

Checks: required fields, unique ids, gold files exist in data/raw, gold slide
numbers are within the PDF, and gold slides carry extractable text (image-only
slides can never be retrieved by the text pipeline).

Run from the project root:  python benchmark/build_benchmark.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_RAW_DIR  # noqa: E402

PARTS_DIR = ROOT / "benchmark" / "parts"
OUTPUT = ROOT / "benchmark" / "course_questions.jsonl"
PART_ORDER = ["L1", "L2", "L3", "L4", "L5", "L6", "L7", "TM", "MH", "OOS", "NM"]
REQUIRED = {"id", "question", "type", "difficulty", "category", "answerable",
            "gold_answer", "key_points", "gold_sources"}
CATEGORIES = {"in_scope", "out_of_scope", "near_miss"}
MIN_SLIDE_CHARS = 40  # below this a slide is effectively image-only


def _slide_texts(filename: str) -> list[str]:
    """Slide text as the pipeline indexes it: PDF text plus any slide transcript."""
    import pymupdf as fitz
    with fitz.open(DATA_RAW_DIR / filename) as doc:
        texts = [page.get_text("text") for page in doc]
    transcript = ROOT / "data" / "transcripts" / f"{filename}.json"
    if transcript.exists():
        for number, text in json.loads(transcript.read_text(encoding="utf-8"))["slides"].items():
            if 1 <= int(number) <= len(texts):
                texts[int(number) - 1] += "\n" + text
    return texts


def main() -> int:
    items, errors, warnings = [], [], []
    for part in PART_ORDER:
        path = PARTS_DIR / f"{part}.jsonl"
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as error:
                errors.append(f"{path.name}:{line_no}: invalid JSON ({error})")

    duplicate_ids = [i for i, n in Counter(item.get("id") for item in items).items() if n > 1]
    errors += [f"duplicate id {i}" for i in duplicate_ids]

    slide_cache: dict[str, list[str]] = {}
    missing_files: set[str] = set()
    for item in items:
        item_id = item.get("id", "?")
        missing = REQUIRED - item.keys()
        if missing:
            errors.append(f"{item_id}: missing fields {sorted(missing)}")
            continue
        if item["category"] not in CATEGORIES:
            errors.append(f"{item_id}: unknown category {item['category']}")
        if item["answerable"] != (item["category"] == "in_scope"):
            errors.append(f"{item_id}: answerable flag does not match category")
        if item["category"] == "in_scope" and not item["gold_sources"]:
            errors.append(f"{item_id}: answerable item without gold_sources")
        for source in item["gold_sources"]:
            filename = source["file"]
            if not (DATA_RAW_DIR / filename).exists():
                # Admin-uploaded files live only in Qdrant; copy them to data/raw
                # to get slide-range and slide-text checks.
                missing_files.add(filename)
                continue
            if filename not in slide_cache:
                slide_cache[filename] = _slide_texts(filename)
            pages = slide_cache[filename]
            for slide in source["slides"]:
                if not 1 <= slide <= len(pages):
                    errors.append(f"{item_id}: slide {slide} out of range for {filename}")
                elif len(pages[slide - 1].strip()) < MIN_SLIDE_CHARS:
                    warnings.append(f"{item_id}: {filename} slide {slide} has almost no text")

    warnings += [f"{name} is not in data/raw; its slide numbers were not checked"
                 for name in sorted(missing_files)]
    for warning in warnings:
        print(f"WARN  {warning}")
    for error in errors:
        print(f"ERROR {error}")
    if errors:
        print(f"\n{len(errors)} error(s); benchmark not written.")
        return 1

    with OUTPUT.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(items)} items to {OUTPUT.relative_to(ROOT)}")
    print("By category:", dict(Counter(item["category"] for item in items)))
    print("By type:    ", dict(Counter(item["type"] for item in items)))
    print("By difficulty:", dict(Counter(item["difficulty"] for item in items)))
    lectures = Counter(
        source["file"] for item in items for source in item["gold_sources"]
    )
    print("Gold sources per file:", dict(sorted(lectures.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
