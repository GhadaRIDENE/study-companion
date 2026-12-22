"""
Build a frozen evaluation collection from data/raw with a chosen embedding model.

The live collection (used by the app) is never touched: each model gets its own
collection named eval__<model>, rebuilt from scratch, so every model is compared
on exactly the same files and the numbers stay reproducible after admin uploads.

Run from the project root:
  python benchmark/reindex.py --embedding minilm
  python benchmark/reindex.py --embedding bge-small
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_RAW_DIR, EMBEDDING_MODELS  # noqa: E402
from knowledge_base.pipeline import process_file  # noqa: E402
from knowledge_base.vector_store import collection_count, reset_collection  # noqa: E402

SUPPORTED = {".pdf", ".pptx", ".ipynb"}


def eval_collection(model_key: str) -> str:
    return f"eval__{model_key}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embedding", required=True, choices=sorted(EMBEDDING_MODELS))
    args = parser.parse_args()

    collection = eval_collection(args.embedding)
    files = sorted(path for path in DATA_RAW_DIR.iterdir() if path.suffix.lower() in SUPPORTED)
    print(f"Model: {EMBEDDING_MODELS[args.embedding]['name']}")
    print(f"Collection: {collection} (rebuilt from scratch, {len(files)} files)")

    reset_collection(collection)
    started = time.perf_counter()
    for path in files:
        summary = process_file(
            path,
            topic="Lectures",
            source_name=path.name,
            model_key=args.embedding,
            collection=collection,
        )
        print(f"  {path.name:40} {summary['chunks']:4} chunks")

    print(f"Done: {collection_count(collection)} chunks in {time.perf_counter() - started:.0f}s")
    print(f"Next: python benchmark/run_eval.py --embedding {args.embedding}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
