"""
Loaders turn raw course files into a common in-memory representation:

    RawDocument(
        source_path,
        doc_type,          # "pdf" | "pptx" | "notebook_markdown" | "notebook_code"
        units=[RawUnit(text, unit_index, metadata), ...]
    )

Design choice: notebook code cells are kept SEPARATE from prose (slides,
notes, markdown cells). Code should never be lowercased, stemmed, or
lemmatized -- that would break identifiers and syntax. Only prose goes
through the linguistic preprocessing pipeline in preprocessing.py.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Literal
from html.parser import HTMLParser
from urllib.parse import quote, urljoin
from urllib.request import Request, urlopen

import pymupdf as fitz  # PyMuPDF (modern import path)
import nbformat
from pptx import Presentation

DocType = Literal["pdf", "pptx", "notebook_markdown", "notebook_code"]


@dataclass
class BookRecommendation:
    source: str
    external_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    description: str = ""
    subjects: list[str] = field(default_factory=list)
    url: str = ""
    published_year: int | None = None


@dataclass
class RawUnit:
    text: str
    unit_index: int              # page number / slide number / cell index
    metadata: dict = field(default_factory=dict)


@dataclass
class RawDocument:
    source_path: str
    doc_type: DocType
    units: list[RawUnit]


def load_pdf(path: str | Path) -> RawDocument:
    """One unit per page."""
    path = Path(path)
    units = []
    with fitz.open(path) as doc:
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            if text.strip():
                units.append(RawUnit(text=text, unit_index=page_num,
                                      metadata={"page": page_num + 1}))
    return RawDocument(source_path=str(path), doc_type="pdf", units=units)


def load_pptx(path: str | Path) -> RawDocument:
    """One unit per slide; concatenates all text frames on that slide."""
    path = Path(path)
    prs = Presentation(path)
    units = []
    for idx, slide in enumerate(prs.slides):
        pieces = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    line = "".join(run.text for run in para.runs)
                    if line.strip():
                        pieces.append(line)
            # speaker notes often carry the real explanation
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            note = slide.notes_slide.notes_text_frame.text
            if note.strip():
                pieces.append(f"[notes] {note}")
        text = "\n".join(pieces)
        if text.strip():
            units.append(RawUnit(text=text, unit_index=idx,
                                  metadata={"slide": idx + 1}))
    return RawDocument(source_path=str(path), doc_type="pptx", units=units)


def load_notebook(path: str | Path) -> tuple[RawDocument, RawDocument]:
    """
    Returns TWO documents: one for markdown/prose cells (goes through
    the linguistic pipeline), one for code cells (kept verbatim, only
    whitespace-normalized later).
    """
    path = Path(path)
    nb = nbformat.read(path, as_version=4)

    md_units, code_units = [], []
    for idx, cell in enumerate(nb.cells):
        if not cell.source.strip():
            continue
        if cell.cell_type == "markdown":
            md_units.append(RawUnit(text=cell.source, unit_index=idx,
                                     metadata={"cell": idx, "cell_type": "markdown"}))
        elif cell.cell_type == "code":
            code_units.append(RawUnit(text=cell.source, unit_index=idx,
                                       metadata={"cell": idx, "cell_type": "code"}))

    md_doc = RawDocument(source_path=str(path), doc_type="notebook_markdown", units=md_units)
    code_doc = RawDocument(source_path=str(path), doc_type="notebook_code", units=code_units)
    return md_doc, code_doc


def load_any(path: str | Path) -> list[RawDocument]:
    """Dispatch on file extension. Returns a list because notebooks yield two docs."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return [load_pdf(path)]
    if suffix == ".pptx":
        return [load_pptx(path)]
    if suffix == ".ipynb":
        return list(load_notebook(path))
    raise ValueError(f"Unsupported file type: {suffix} ({path})")


def fetch_open_library(query: str, limit: int = 5) -> list[BookRecommendation]:
    """Fetch only books with a public ebook/scan, not borrow-only records."""
    if not query.strip():
        return []
    url = (
        "https://openlibrary.org/search.json?q="
        f"{quote(query)}&limit={max(1, min(limit, 20))}"
        "&fields=key,title,author_name,first_publish_year,subject,description,"
        "ebook_access,ia,public_scan_b"
    )
    request = Request(url, headers={"User-Agent": "StudyCompanion/1.0"})
    try:
        with urlopen(request, timeout=15) as response:
            payload = json.load(response)
    except Exception:
        return []

    recommendations = []
    for item in payload.get("docs", []):
        if item.get("ebook_access") != "public":
            continue
        title = (item.get("title") or "").strip()
        key = item.get("key") or title
        if not title:
            continue
        description = item.get("description", "")
        if isinstance(description, dict):
            description = description.get("value", "")
        archive_ids = item.get("ia", [])
        public_url = (
            f"https://archive.org/details/{archive_ids[0]}"
            if archive_ids else urljoin("https://openlibrary.org", key)
        )
        recommendations.append(BookRecommendation(
            source="openlibrary", external_id=key, title=title,
            authors=item.get("author_name", [])[:5], description=description or "",
            subjects=item.get("subject", [])[:10],
            url=public_url,
            published_year=item.get("first_publish_year"),
        ))
    return recommendations


def search_open_access_papers(query: str, limit: int = 5) -> list[BookRecommendation]:
    """Find papers whose OpenAlex record confirms an open-access location."""
    if not query.strip():
        return []
    url = (
        "https://api.openalex.org/works?search="
        f"{quote(query)}&per-page={max(1, min(limit, 20))}"
        "&filter=is_oa:true"
    )
    request = Request(url, headers={"User-Agent": "StudyCompanion/1.0"})
    try:
        with urlopen(request, timeout=15) as response:
            payload = json.load(response)
    except Exception:
        return []
    papers = []
    for item in payload.get("results", []):
        open_access = item.get("open_access", {})
        location = item.get("best_oa_location") or {}
        paper_url = location.get("pdf_url") or location.get("landing_page_url")
        if not paper_url or not open_access.get("is_oa"):
            continue
        authors = [
            author.get("author", {}).get("display_name", "")
            for author in item.get("authorships", [])[:5]
        ]
        abstract = item.get("abstract_inverted_index") or {}
        abstract_text = " ".join(abstract.keys())
        papers.append(BookRecommendation(
            source="openalex",
            external_id=item.get("id", item.get("title", "")),
            title=item.get("title", "Untitled paper"),
            authors=[author for author in authors if author],
            description=abstract_text,
            url=paper_url,
            published_year=item.get("publication_year"),
        ))
    return papers


def fetch_wikipedia_summary(title: str) -> BookRecommendation:
    """Fetch a public Wikipedia summary for a selected book title."""
    headers = {"User-Agent": "StudyCompanion/1.0"}
    page_title = title
    summary_url = (
        "https://en.wikipedia.org/api/rest_v1/page/summary/"
        f"{quote(page_title.replace(' ', '_'), safe='()')}"
    )
    try:
        request = Request(summary_url, headers=headers)
        with urlopen(request, timeout=15) as response:
            payload = json.load(response)
    except Exception as exact_page_error:
        search_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={quote(title)}&format=json&utf8=1&srlimit=1"
        )
        try:
            request = Request(search_url, headers=headers)
            with urlopen(request, timeout=15) as response:
                search_payload = json.load(response)
            search_results = search_payload.get("query", {}).get("search", [])
            if not search_results:
                raise ValueError(f"No Wikipedia article found for '{title}'.") from exact_page_error
            page_title = search_results[0]["title"]
            summary_url = (
                "https://en.wikipedia.org/api/rest_v1/page/summary/"
                f"{quote(page_title.replace(' ', '_'), safe='()')}"
            )
            request = Request(summary_url, headers=headers)
            with urlopen(request, timeout=15) as response:
                payload = json.load(response)
        except Exception as search_error:
            raise ValueError(f"No Wikipedia information found for '{title}'.") from search_error

    page_url = payload.get("content_urls", {}).get("desktop", {}).get("page", summary_url)
    return BookRecommendation(
        source="wikipedia",
        external_id=payload.get("pageid", title),
        title=payload.get("title", title),
        description=payload.get("extract", ""),
        url=page_url,
    )


def search_wikipedia(query: str, limit: int = 5) -> list[BookRecommendation]:
    """Return Wikipedia article candidates without downloading their content."""
    if not query.strip():
        return []
    search_url = (
        "https://en.wikipedia.org/w/api.php?action=query&list=search"
        f"&srsearch={quote(query)}&format=json&utf8=1&srlimit={max(1, min(limit, 20))}"
    )
    request = Request(search_url, headers={"User-Agent": "StudyCompanion/1.0"})
    try:
        with urlopen(request, timeout=15) as response:
            payload = json.load(response)
    except Exception:
        return []
    return [
        BookRecommendation(
            source="wikipedia",
            external_id=str(item["pageid"]),
            title=item["title"],
            url=f"https://en.wikipedia.org/wiki/{quote(item['title'].replace(' ', '_'), safe='()')}",
        )
        for item in payload.get("query", {}).get("search", [])
    ]


class _ReadableHTML(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._capture = False
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "nav", "footer", "header", "aside"}:
            self._ignored_depth += 1
        elif self._ignored_depth == 0 and tag in {"title", "h1", "h2", "h3", "p", "li"}:
            self._capture = True

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "nav", "footer", "header", "aside"}:
            self._ignored_depth = max(0, self._ignored_depth - 1)
        elif tag in {"title", "h1", "h2", "h3", "p", "li"}:
            self._capture = False

    def handle_data(self, data: str) -> None:
        if self._capture and self._ignored_depth == 0 and data.strip():
            self.parts.append(" ".join(data.split()))


def extract_html_text(html: str) -> str:
    parser = _ReadableHTML()
    parser.feed(html)
    return "\n".join(parser.parts)


def fetch_web_page(url: str) -> BookRecommendation:
    """Extract readable prose from a public blog or web page."""
    request = Request(url, headers={"User-Agent": "StudyCompanion/1.0"})
    with urlopen(request, timeout=15) as response:
        html = response.read().decode("utf-8", errors="replace")
    text = extract_html_text(html)
    return BookRecommendation(
        source="web_page", external_id=url,
        title=(text.splitlines()[0] if text else url)[:300],
        description=text[:12000], url=url,
    )
