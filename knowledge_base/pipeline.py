"""
Single entry point that both the CLI demo and the Streamlit app call.
This is Milestone 1 (loaders/preprocessing) + Milestone 2 (chunk/embed/store)
combined into one function per file, with a callback for progress reporting.
"""

import json
import uuid
from pathlib import Path
from typing import Callable

from knowledge_base.chunker import Chunk, chunk_code_units, chunk_prose_units
from knowledge_base.embed import embed_texts
from knowledge_base.loaders import load_any
from knowledge_base.loaders import BookRecommendation, RawUnit, fetch_web_page
from knowledge_base.vector_store import add_chunks

ProgressFn = Callable[[str], None]
TRANSCRIPTS_DIR = Path(__file__).resolve().parent.parent / "data" / "transcripts"


def _noop(_msg: str) -> None:
    pass


def _add_slide_transcripts(raw_doc, source_name: str) -> int:
    """Merge data/transcripts/<file name>.json into slides whose content is an image
    (formulas, charts), so they become searchable under their own slide number."""
    transcript_path = TRANSCRIPTS_DIR / f"{source_name}.json"
    if raw_doc.doc_type not in ("pdf", "pptx") or not transcript_path.exists():
        return 0
    slides = json.loads(transcript_path.read_text(encoding="utf-8"))["slides"]
    units = {unit.unit_index: unit for unit in raw_doc.units}
    for slide_number, text in slides.items():
        index = int(slide_number) - 1
        addition = f"[slide image transcript] {text}"
        if index in units:
            units[index].text = f"{units[index].text}\n{addition}"
        else:
            units[index] = RawUnit(text=addition, unit_index=index, metadata={"page": index + 1})
    raw_doc.units = [units[index] for index in sorted(units)]
    return len(slides)


def process_file(path: str | Path, topic: str | None = None,
                  progress: ProgressFn = _noop,
                  source_name: str | None = None,
                  model_key: str | None = None,
                  collection: str | None = None) -> dict:
    """
    Runs one file through the full pipeline and returns a summary dict:
        {"documents": int, "chunks": int, "tokens": int, "doc_types": [...]}
    model_key / collection default to the app's model and live collection;
    the benchmark re-indexer passes its own to build evaluation collections.
    """
    path = Path(path)
    progress(f"Loading {path.name} ...")
    raw_docs = load_any(path)

    summary = {"documents": 0, "chunks": 0, "tokens": 0, "doc_types": []}

    for raw_doc in raw_docs:
        doc_id = str(uuid.uuid4())
        transcribed = _add_slide_transcripts(raw_doc, source_name or path.name)
        if transcribed:
            progress(f"Added transcripts for {transcribed} image-only slide(s).")

        is_code = raw_doc.doc_type == "notebook_code"
        progress(f"Chunking {raw_doc.doc_type} ({len(raw_doc.units)} units) ...")
        chunks: list[Chunk] = (
            chunk_code_units(raw_doc.units) if is_code else chunk_prose_units(raw_doc.units)
        )

        if not chunks:
            continue

        progress(f"Embedding {len(chunks)} chunk(s) ...")
        embeddings = embed_texts([c.text for c in chunks], model_key)

        chunk_ids, documents, metadatas = [], [], []

        for chunk, embedding in zip(chunks, embeddings):
            chunk_id = str(uuid.uuid4())
            display_units = [unit + 1 for unit in chunk.source_units]
            chunk_ids.append(chunk_id)
            documents.append(chunk.text)
            metadatas.append({
                "doc_id": doc_id,
                "source_path": source_name or raw_doc.source_path,
                "doc_type": raw_doc.doc_type,
                "topic": topic or "",
                "source_units": json.dumps(display_units),
            })

        add_chunks(chunk_ids, embeddings, documents, metadatas, collection)

        summary["documents"] += 1
        summary["chunks"] += len(chunks)
        summary["tokens"] += sum(c.token_count for c in chunks)
        summary["doc_types"].append(raw_doc.doc_type)

        progress(f"Stored {len(chunks)} chunks for {raw_doc.doc_type}.")

    return summary


def ingest_recommendations(recommendations: list[BookRecommendation], topic: str | None = None,
                           progress: ProgressFn = _noop) -> dict:
    """Store selected external content through the normal prose RAG pipeline."""
    summary = {"added": 0, "skipped": 0, "chunks": 0, "tokens": 0, "sources": []}
    for book in recommendations:
        doc_id = str(uuid.uuid4())
        searchable_text = "\n".join(filter(None, [
            book.title, f"Authors: {', '.join(book.authors) or 'Unknown author'}",
            f"Subjects: {', '.join(book.subjects)}", book.description,
        ]))
        chunks = chunk_prose_units([RawUnit(searchable_text, 0)])
        summary["sources"].append({
            "source": book.source,
            "title": book.title,
            "url": book.url,
            "characters": len(searchable_text),
            "words": len(searchable_text.split()),
            "preview": searchable_text[:500],
            "chunks": len(chunks),
        })
        if not chunks:
            continue
        progress(f"Embedding {len(chunks)} chunk(s) for {book.title} ...")
        embeddings = embed_texts([chunk.text for chunk in chunks])
        ids, documents, metadatas = [], [], []
        for chunk, embedding in zip(chunks, embeddings):
            chunk_id = str(uuid.uuid4())
            ids.append(chunk_id)
            documents.append(chunk.text)
            metadatas.append({"doc_id": doc_id, "source_path": book.url or book.external_id,
                              "doc_type": book.source, "topic": topic or "",
                              "source_units": "[1]", "title": book.title})
        add_chunks(ids, embeddings, documents, metadatas)
        summary["added"] += 1
        summary["chunks"] += len(chunks)
        summary["tokens"] += sum(chunk.token_count for chunk in chunks)
    return summary


def ingest_page(url: str, topic: str | None = None, progress: ProgressFn = _noop) -> dict:
    return ingest_recommendations([fetch_web_page(url)], topic, progress)
