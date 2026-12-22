"""
Preprocessing pipeline for prose text extracted from course materials.

Pipeline stages, in order:
    1. normalize_text  - unicode cleanup, whitespace cleanup, garbled-glyph flagging
    2. tokenize          - spaCy tokenization (word-level, keeps sentence info)
    3. lemmatize          - lexical reduction for lexical analysis

WHY TWO SEPARATE OUTPUTS (embedding text vs. analysis tokens)
---------------------------------------------------------------
This pipeline produces two different things, for two different jobs:

  * `clean_text`  -> fed to the EMBEDDING model for semantic retrieval.
                     We do NOT lemmatize/lowercase-destroy this, because
                     modern sentence embeddings work best on natural,
                     un-mangled text.

  * `lemmas`       -> used for LEXICAL analysis: keyword extraction,
                     frequent-misconception detection, BM25/hybrid search,
                     and topic tagging (per your project's "Analyse
                     interaction logs, frequent misconceptions" task).

Code cells from notebooks should NEVER go through this pipeline --
route them straight to normalize_code() instead (whitespace-only).
"""

import re
import unicodedata
from dataclasses import dataclass, field

import spacy

from config import SPACY_MODEL

_nlp = None

# Private-use characters have no standard meaning and are commonly emitted
# by broken PDF equation font mappings. Known bullet mappings are cleaned
# before this check so ordinary slide bullets are not reported as corruption.
_SUSPICIOUS_CATEGORIES = {"Co"}
_EQUATION_PUNCTUATION = set("=+-*/^()[]{}")
_KNOWN_BULLET_GLYPHS = "•▪●‣\uf0a1✓"
_PDF_EQUATION_REPLACEMENTS = {
    "\x02": "[",
    "\x03": "]",
    "\x12": "(",
    "\x13": ")",
}
_PDF_EQUATION_RUN_REPLACEMENTS = (
    ("\uf8eb(?:\\s*\uf8ec)*\\s*\uf8ed", "["),
    ("\uf8f6(?:\\s*\uf8f7)*\\s*\uf8f8", "]"),
    ("\uf8ee\\s*\uf8f0", "["),
    ("\uf8f9\\s*\uf8fb", "]"),
)


def _is_suspicious_char(ch: str, text: str = "", index: int = -1) -> bool:
    if ch.isspace() or ord(ch) < 0x80:
        return False
    category = unicodedata.category(ch)
    if category in _SUSPICIOUS_CATEGORIES:
        return True
    if category != "So" or index < 0:
        return False
    window = text[max(0, index - 8):index] + text[index + 1:index + 9]
    return any(char in _EQUATION_PUNCTUATION for char in window)


def _get_nlp():
    global _nlp
    if _nlp is None:
        # keep tagger + attribute_ruler + lemmatizer (needed for accurate
        # lemmatization); drop ner and parser (not needed, saves time) but
        # add a lightweight sentencizer since the parser normally provides
        # sentence boundaries.
        _nlp = spacy.load(SPACY_MODEL, disable=["ner", "parser"])
        _nlp.add_pipe("sentencizer")
    return _nlp


# ---------------------------------------------------------------- #
# Stage 1: normalization
# ---------------------------------------------------------------- #
def normalize_text(text: str) -> tuple[str, list[str]]:
    """
    Light, retrieval-safe normalization:
    - unicode NFKC normalization (fixes weird PDF ligatures/accents)
    - collapse whitespace/newlines from PDF/PPTX extraction artifacts
    - strip bullet/slide-number decorations
    - preserve case and punctuation (embeddings want natural text)
    - detect (and replace) private-use glyphs from broken equation fonts,
      replacing each run with a visible [?] marker rather than silently
      dropping or mis-embedding it

    Returns (clean_text, garbled_chars_found).
    """
    text = unicodedata.normalize("NFKC", text)
    for pattern, replacement in _PDF_EQUATION_RUN_REPLACEMENTS:
        text = re.sub(pattern, replacement, text)
    for source, replacement in _PDF_EQUATION_REPLACEMENTS.items():
        text = text.replace(source, replacement)
    text = re.sub(f"[{re.escape(_KNOWN_BULLET_GLYPHS)}]", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)               # newlines -> space
    text = re.sub(r"\bpage\s*\d+\s*(of\s*\d+)?\b", "", text, flags=re.I)

    garbled_chars = sorted({
        ch for index, ch in enumerate(text)
        if _is_suspicious_char(ch, text, index)
    })
    if garbled_chars:
        # collapse each run of garbled glyphs into one [?] marker so a
        # reader (or the Tutor agent later) can see "something was here
        # and couldn't be extracted" instead of a wrong symbol or silence
        pattern = "[" + re.escape("".join(garbled_chars)) + "]+"
        text = re.sub(pattern, " [?] ", text)

    text = re.sub(r"\s{2,}", " ", text)                 # collapse whitespace
    return text.strip(), garbled_chars


def normalize_code(code: str) -> str:
    """Whitespace-only cleanup for code cells. Never lowercase or stem code."""
    return code.strip("\n")


# ---------------------------------------------------------------- #
# Stage 2 & 3: tokenization + lemmatization/stemming
# ---------------------------------------------------------------- #
@dataclass
class ProcessedText:
    clean_text: str           # for embeddings
    sentences: list[str]      # for chunking
    tokens: list[str]         # raw word tokens (lowercased, no stopwords/punct)
    lemmas: list[str]         # lemmatized tokens -- used for lexical analysis
    garbled_chars: list[str] = field(default_factory=list)  # non-empty => flag for manual review


def process_prose(raw_text: str) -> ProcessedText:
    clean, garbled_chars = normalize_text(raw_text)
    doc = _get_nlp()(clean)

    sentences = [s.text.strip() for s in doc.sents if s.text.strip()]

    tokens, lemmas = [], []
    for tok in doc:
        if tok.is_space or tok.is_punct or tok.is_stop:
            continue
        if not tok.is_alpha:
            continue
        low = tok.text.lower()
        tokens.append(low)
        lemmas.append(tok.lemma_.lower())

    return ProcessedText(
        clean_text=clean,
        sentences=sentences,
        tokens=tokens,
        lemmas=lemmas,
        garbled_chars=garbled_chars,
    )


if __name__ == "__main__":
    sample = """
    •  Page 3 of 12
    Gradient Descent

    Gradient   descent  is an iterative optimization algorithm used to
    minimize a loss function by moving in the direction of steepest descent.
    Students often confuse the LEARNING RATE with the number of epochs.
    """
    result = process_prose(sample)
    print("CLEAN TEXT:\n", result.clean_text, "\n")
    print("SENTENCES:", result.sentences, "\n")
    print("TOKENS   :", result.tokens, "\n")
    print("LEMMAS   :", result.lemmas, "\n")

    broken_sample = "Var(X) = E \u2764 (X -E[X]) 2\u2764 (1)"
    broken_result = process_prose(broken_sample)
    print("\n--- garbled-glyph example ---")
    print("CLEAN TEXT:", broken_result.clean_text)
    print("GARBLED CHARS FOUND:", broken_result.garbled_chars)

    heart_variants_sample = "Var(X) = E \U0001F5A4 X2 -2XE[X] + E[X]2\u2764 (2)"
    heart_result = process_prose(heart_variants_sample)
    print("\n--- mixed heart-variant example ---")
    print("CLEAN TEXT:", heart_result.clean_text)
    print("GARBLED CHARS FOUND:", heart_result.garbled_chars)