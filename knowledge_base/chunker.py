"""
Turns RawUnits (pages/slides/cells) into retrieval-sized Chunks.

Prose units are re-split at the SENTENCE level (not the page/slide level)
and regrouped into ~CHUNK_SIZE_TOKENS chunks with ~CHUNK_OVERLAP_TOKENS
overlap, because a page/slide boundary is not a meaningful semantic
boundary -- a sentence can be cut in half at the bottom of a slide.

Code cells are NOT re-split at the sentence level (that would butcher
syntax). Each code cell becomes its own chunk, since notebook cells are
usually already a coherent unit (one function, one exercise step).
"""

from dataclasses import dataclass, field

from config import CHUNK_OVERLAP_TOKENS, CHUNK_SIZE_TOKENS
from knowledge_base.loaders import RawUnit
from knowledge_base.preprocessing import normalize_code, process_prose


@dataclass
class Chunk:
    text: str                       # clean_text -> what gets embedded
    token_count: int
    source_units: list[int] = field(default_factory=list)   # page/slide/cell indices covered
    lemmas: list[str] = field(default_factory=list)          # for the lexical table


def chunk_prose_units(units: list[RawUnit]) -> list[Chunk]:
    chunks: list[Chunk] = []
    buf_sentences: list[str] = []
    buf_lemmas: list[str] = []
    buf_tokens = 0
    buf_unit_indices: set[int] = set()

    def flush():
        if buf_sentences:
            chunks.append(Chunk(
                text=" ".join(buf_sentences),
                token_count=buf_tokens,
                source_units=sorted(buf_unit_indices),
                lemmas=list(buf_lemmas),
            ))

    for unit in units:
        processed = process_prose(unit.text)
        # crude per-sentence token/lemma split, reusing the already-computed lemmas
        # (good enough for a lab-project chunker; refine later if needed)
        for sent in processed.sentences:
            sent_tokens = len(sent.split())

            if buf_tokens + sent_tokens > CHUNK_SIZE_TOKENS and buf_sentences:
                flush()
                # carry the tail of the previous chunk forward as overlap
                overlap_sentences, overlap_tokens = [], 0
                for s in reversed(buf_sentences):
                    t = len(s.split())
                    if overlap_tokens + t > CHUNK_OVERLAP_TOKENS:
                        break
                    overlap_sentences.insert(0, s)
                    overlap_tokens += t
                buf_sentences = overlap_sentences
                buf_tokens = overlap_tokens
                buf_lemmas = []
                buf_unit_indices = {unit.unit_index}

            buf_sentences.append(sent)
            buf_tokens += sent_tokens
            buf_unit_indices.add(unit.unit_index)

        buf_lemmas.extend(processed.lemmas)

    flush()
    return chunks


def chunk_code_units(units: list[RawUnit]) -> list[Chunk]:
    chunks = []
    for unit in units:
        text = normalize_code(unit.text)
        if not text.strip():
            continue
        chunks.append(Chunk(
            text=text,
            token_count=len(text.split()),
            source_units=[unit.unit_index],
            lemmas=[],   # no lexical analysis on code
        ))
    return chunks
