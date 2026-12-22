"""Course-grounded Tutor: retrieve context first, then ask Ollama to answer."""

import json
import re
import time
from pathlib import Path
from typing import Callable
from urllib.request import Request, urlopen

from config import LOCAL_LLM_MODEL, RETRIEVAL_MODE, TUTOR_DOC_TYPES, max_distance_for
from knowledge_base.embed import embed_query
from knowledge_base.hybrid import HybridIndex
from knowledge_base.vector_store import all_chunks, collection_count, search

OLLAMA_URL = "http://localhost:11434/api/generate"
KEEP_ALIVE = "30m"  # CHANGED: keep the model in memory between requests


def _ollama_options(max_tokens: int) -> dict:
    return {
        "temperature": 0.0,
        "num_predict": max_tokens,
        "repeat_last_n": 64,      # CHANGED: was 128
        "repeat_penalty": 1.05,   # CHANGED: was 1.2 (caused odd phrasing)
        "num_ctx": 4096,          # CHANGED: explicit context size (enough for 4 chunks)
    }


def _ollama_generate(
    prompt: str,
    max_tokens: int,
    response_format: str | dict | None = None,
    llm_model: str | None = None,
) -> str:
    request_payload = {
        "model": llm_model or LOCAL_LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "keep_alive": KEEP_ALIVE,  # CHANGED
        "options": _ollama_options(max_tokens),
    }
    if response_format is not None:
        request_payload["format"] = response_format
    payload = json.dumps(request_payload).encode("utf-8")
    request = Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    return result.get("response", "").strip()


def _ollama_generate_stream(prompt: str, max_tokens: int, llm_model: str | None = None):
    """Yield generated text fragments from Ollama as they arrive."""
    request_payload = {
        "model": llm_model or LOCAL_LLM_MODEL,
        "prompt": prompt,
        "stream": True,
        "keep_alive": KEEP_ALIVE,  # CHANGED
        "options": _ollama_options(max_tokens),
    }
    payload = json.dumps(request_payload).encode("utf-8")
    request = Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.strip():
                continue
            message = json.loads(line)
            fragment = message.get("response", "")
            if fragment:
                yield fragment


def warm_up() -> None:
    """NEW: call once at app startup so the first real question is not slow."""
    try:
        embed_query("warm up")
    except Exception as error:
        print(f"[RAG] Embedding warm-up failed: {error}")
    try:
        _ollama_generate("Say OK.", max_tokens=4)
    except Exception as error:
        print(f"[RAG] LLM warm-up failed: {error}")


def split_exam_questions(exam_text: str) -> list[str]:
    """Split exam questions, resetting numbering at each exercise heading."""

    def shared_preamble(text: str) -> str:
        labels = list(re.finditer(
            r"(?im)^\s*(?:instructions?|scenario|context|background|dataset|given)\s*:",
            text,
        ))
        return text[labels[0].start():].strip() if labels else ""

    def split_numbered_block(block: str, context: str, exercise_number: int | None) -> list[str]:
        block = re.split(
            r"(?i)\b(?:grading criteria|good luck!?|end of exam)\b",
            block,
            maxsplit=1,
        )[0].strip()
        markers = list(re.finditer(r"(?<!\S)(\d+)[.)]\s+", block))
        ordered_markers = []
        for marker in markers:
            if int(marker.group(1)) == len(ordered_markers) + 1:
                ordered_markers.append(marker)

        if not ordered_markers:
            return [f"{context}\n\n{block}".strip()] if block else []

        block_context = block[:ordered_markers[0].start()].strip()
        parts = [part for part in (context, block_context) if part]
        question_context = "\n\n".join(parts)
        extracted = []
        for index, marker in enumerate(ordered_markers):
            end = (
                ordered_markers[index + 1].start()
                if index + 1 < len(ordered_markers)
                else len(block)
            )
            question = block[marker.end():end].strip()
            if question:
                label = f"Question {marker.group(1)}"
                if exercise_number is not None:
                    label = f"Exercise {exercise_number}, {label}"
                extracted.append(f"{question_context}\n\n{label}: {question}".strip())
        return extracted

    exercise_pattern = re.compile(r"(?i)(?<!\w)(?:ex|exercise)\s+(\d+)\s*:")
    exercises = list(exercise_pattern.finditer(exam_text))
    if exercises:
        common_context = shared_preamble(exam_text[:exercises[0].start()])
        extracted = []
        for index, heading in enumerate(exercises):
            end = exercises[index + 1].start() if index + 1 < len(exercises) else len(exam_text)
            heading_text = heading.group(0).strip()
            section = exam_text[heading.end():end]
            context = "\n\n".join(
                part for part in (common_context, heading_text) if part
            )
            extracted.extend(
                split_numbered_block(section, context, int(heading.group(1)))
            )
        if extracted:
            return extracted

    questions_heading = re.search(r"(?i)\bquestions\b\s*:", exam_text)
    if questions_heading is None:
        question_section_start = re.search(r"(?<!\S)1[.)]\s+", exam_text)
        if question_section_start is None:
            raise ValueError("Could not find a numbered question list in the exam text.")
        preamble = exam_text[:question_section_start.start()]
        question_section = exam_text[question_section_start.start():]
    else:
        preamble = exam_text[:questions_heading.start()]
        question_section = exam_text[questions_heading.end():]
    return split_numbered_block(question_section, shared_preamble(preamble), None)


def _ranges(units: list[int]) -> str:
    values = sorted(set(units))
    if not values:
        return ""
    ranges = []
    start = previous = values[0]
    for value in values[1:]:
        if value != previous + 1:
            ranges.append((start, previous))
            start = value
        previous = value
    ranges.append((start, previous))
    return ", ".join(
        str(start) if start == end else f"{start}-{end}"
        for start, end in ranges
    )


def format_source(path: str, units: list[int] | str | None) -> str:
    filename = Path(path.replace("\\", "/")).stem
    if isinstance(units, str):
        unit_numbers = [int(value) for value in re.findall(r"\d+", units)]
    elif isinstance(units, int):
        unit_numbers = [units]
    else:
        unit_numbers = []
        for value in units or []:
            try:
                unit_numbers.append(int(value))
            except (TypeError, ValueError):
                continue
    ranges = _ranges(unit_numbers)
    return f"{filename} · slides {ranges}" if ranges else filename


# ---------------------------------------------------------------------------
# CHANGED: length handling
# ---------------------------------------------------------------------------
_WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_BRIEF_CUES = re.compile(
    r"\b(brief|briefly|short|concise|quick|quickly|in a nutshell)\b", re.IGNORECASE
)
_MATH_CUES = re.compile(
    r"\b(calculate|compute|formula|equation|similarity|distance|derive|solve|"
    r"ex\s*\d+|exercise\s*\d+)\b",
    re.IGNORECASE,
)


def _requested_sentence_count(question: str) -> int | None:
    """Read 'in exactly 3 sentences', 'in three sentences', or a 'brief' request."""
    match = re.search(
        r"\b(?:in|exactly|using|within)\s+(\d+|one|two|three|four|five)\s+sentences?\b",
        question,
        re.IGNORECASE,
    )
    if match:
        value = match.group(1).lower()
        return int(value) if value.isdigit() else _WORD_NUMBERS[value]
    if re.search(r"\bone[- ]sentence\b", question, re.IGNORECASE):
        return 1
    if _BRIEF_CUES.search(question):
        return 2  # "brief" defaults to 2 sentences
    return None


def _output_token_budget(question: str, sentence_count: int | None) -> int:
    """Use a request-aware safety ceiling instead of one fixed answer limit."""
    if sentence_count is not None:
        return max(80, sentence_count * 70)  # CHANGED: was max(80, n * 80)
    return max(512, min(2048, len(question.split()) * 40))


def _trim_to_sentences(text: str, n: int) -> str:
    """NEW: hard-enforce the sentence limit; citation labels stay with their sentence."""
    text = text.strip()
    if text.lower().startswith("i don't know"):
        return text
    parts = re.split(r"(?<=[.!?\]])\s+(?=[A-Z$])", text)
    return " ".join(parts[:n])


def _normalise_citations(answer: str, source_count: int) -> str:
    def replace_group(match: re.Match) -> str:
        numbers = sorted({int(value) for value in re.findall(r"\[(\d+)\]", match.group())})
        return "".join(f"[{number}]" for number in numbers if number <= source_count)

    answer = re.sub(r"\[\d+\](?:[,; ]*\[\d+\])*", replace_group, answer)
    # NEW: ". [1]" -> "[1]."
    answer = re.sub(r"([.!?])[ \t]*((?:\[\d+\])+)", r"\2\1", answer)
    # NEW: "data [1]" keeps one space, but no space before punctuation
    answer = re.sub(r"[ \t]+([.,;!?])", r"\1", answer)
    return answer


_hybrid_indexes: dict[str, tuple[int, HybridIndex]] = {}


def _hybrid_index(collection: str | None) -> HybridIndex:
    """In-memory copy of the collection for hybrid search; rebuilt when its chunk count changes
    (a document was added or deleted)."""
    key = collection or ""
    count = collection_count(collection)
    cached = _hybrid_indexes.get(key)
    if cached is None or cached[0] != count:
        _hybrid_indexes[key] = (count, HybridIndex(all_chunks(collection)))
    return _hybrid_indexes[key][1]


def retrieve(
    question: str,
    k: int = 4,
    doc_types: tuple[str, ...] = TUTOR_DOC_TYPES,
    model_key: str | None = None,
    collection: str | None = None,
    mode: str | None = None,
) -> dict:
    """Embed the question and return the top-k chunks before any distance filtering.
    Shared by answer_question() and the benchmark runner; model_key / collection default to
    the app's model and live collection, mode to RETRIEVAL_MODE (dense | hybrid | rerank).
    best_distance is the distance of the closest chunk by embeddings (used by the refusal gate)."""
    mode = (mode or RETRIEVAL_MODE).lower()
    embedding_started = time.perf_counter()
    try:
        query_embedding = embed_query(question, model_key)
    except Exception as error:
        raise RuntimeError(f"Query embedding failed: {error}") from error
    embedding_seconds = time.perf_counter() - embedding_started

    if mode != "dense":
        search_started = time.perf_counter()
        try:
            index = _hybrid_index(collection)
            ranked = index.search(question, query_embedding, k, mode, doc_types)
        except Exception as error:
            raise RuntimeError(f"Hybrid retrieval failed: {error}") from error
        hits = [{"document": index.chunks[i]["document"], "metadata": index.chunks[i]["metadata"],
                 "distance": distance} for i, distance in ranked]
        best = index.search(question, query_embedding, 1, "dense", doc_types)
        return {
            "hits": hits,
            "best_distance": best[0][1] if best else None,
            "mode": mode,
            "embedding_seconds": embedding_seconds,
            "search_seconds": time.perf_counter() - search_started,
        }

    search_started = time.perf_counter()
    try:
        results = search(
            query_embedding,
            k=k,
            where={"doc_type": {"$in": list(doc_types)}},
            collection=collection,
        )
    except Exception as error:
        raise RuntimeError(f"Qdrant retrieval failed: {error}") from error
    search_seconds = time.perf_counter() - search_started

    hits = [
        {"document": document, "metadata": metadata, "distance": distance}
        for document, metadata, distance in zip(
            results.get("documents", [[]])[0],
            results.get("metadatas", [[]])[0],
            results.get("distances", [[]])[0],
        )
    ]
    return {
        "hits": hits,
        "best_distance": hits[0]["distance"] if hits else None,
        "mode": mode,
        "embedding_seconds": embedding_seconds,
        "search_seconds": search_seconds,
    }


def answer_question(
    question: str,
    k: int = 4,
    strict: bool = True,
    on_chunk: Callable[[str], None] | None = None,
    model_key: str | None = None,
    collection: str | None = None,
    llm_model: str | None = None,
) -> dict:
    """Answer from indexed evidence, optionally delivering answer fragments as generated.
    model_key / collection / llm_model default to the app's configuration."""
    requested_sentences = _requested_sentence_count(question)
    retrieval_k = min(k, 2) if requested_sentences is not None and requested_sentences <= 3 else k
    retrieval = retrieve(question, k=retrieval_k, model_key=model_key, collection=collection)
    embedding_seconds = retrieval["embedding_seconds"]
    search_seconds = retrieval["search_seconds"]
    retrieval_seconds = embedding_seconds + search_seconds
    print(f"[RAG] Query embedding: {embedding_seconds:.3f}s")
    print(f"[RAG] Vector search:   {search_seconds:.3f}s")
    print(f"[RAG] Retrieval total: {retrieval_seconds:.3f}s")

    max_distance = max_distance_for(model_key)
    context_parts = []
    citations = []
    accepted_distances = []
    # Dense search keeps each chunk that is close enough. Hybrid search decides once, on the closest
    # chunk by embeddings: if the question is in scope, every hybrid chunk is kept, because a chunk
    # found by keywords (e.g. "N-1" in another lecture) can be far in embedding space yet needed.
    hybrid = retrieval.get("mode", "dense") != "dense"
    in_scope = retrieval.get("best_distance") is not None and retrieval["best_distance"] <= max_distance
    for hit in retrieval["hits"]:
        document, metadata, distance = hit["document"], hit["metadata"], hit["distance"]
        if (not in_scope) if hybrid else distance > max_distance:
            continue
        index = len(context_parts) + 1
        source = metadata.get("source_path", "unknown source")
        source_units = metadata.get("source_units", "")
        citation = f"[{index}] {format_source(source, source_units)}"
        citations.append(citation)
        context_parts.append(f"SOURCE {index}: {citation}\n{document}")
        accepted_distances.append(distance)

    if not context_parts:
        return {
            "answer": "I don't know based on the available study material.",
            "citations": [], "cited_inline": False, "context_chunks": 0, "rag_used": False,
            "retrieval_seconds": retrieval_seconds, "generation_seconds": 0.0,
            "embedding_seconds": embedding_seconds, "search_seconds": search_seconds,
            "distances": accepted_distances, "evidence": "", "evidence_chunks": [],
        }

    unsupported_response = (
        "I don't know based on the available course materials. The retrieved sources do not contain enough information to answer this."
        if strict else
        "Say clearly which part is not covered by the supplied course materials. Do not fill gaps from memory."
    )
    length_instruction = (
        f"Write exactly {requested_sentences} complete sentence{'s' if requested_sentences != 1 else ''}."
        if requested_sentences is not None
        else "Use only as many complete sentences as the question needs."
    )
    max_tokens = _output_token_budget(question, requested_sentences)

    # CHANGED: LaTeX / exam rules are only added when the question needs them,
    # so simple questions get a short prompt and a short answer.
    extra_rules = ""
    if requested_sentences is None and _MATH_CUES.search(question):
        extra_rules = (
            "- For multi-part or exam questions, answer each requested part and show "
            "calculation steps only when the values and method are in the sources.\n"
            "- Use valid Markdown and LaTeX for formulas, for example:\n"
            "$$\\text{cosine similarity}(A,B)=\\frac{A \\cdot B}{\\|A\\|\\,\\|B\\|}$$\n"
        )

    # CHANGED: shorter, simpler prompt (small local models follow it better)
    prompt = f"""You are a tutor for an Introduction to Data Science course.
Use ONLY the sources below. If they do not answer the question, reply: "{unsupported_response}"
Do not use outside knowledge or invent facts.

Rules:
- {length_instruction}
- No headings, bullet points, preamble, or sources list.
- End each sentence with its source label, e.g. [1]. Only cite a source that explicitly states the claim. Use ascending order if citing several.
- Do not repeat yourself. Stop after answering.
{extra_rules}
Question: {question}

Sources:
{chr(10).join(context_parts)}
"""
    generation_started = time.perf_counter()
    try:
        if on_chunk is None:
            answer = _ollama_generate(prompt, max_tokens, llm_model=llm_model)
        else:
            answer_parts = []
            for fragment in _ollama_generate_stream(prompt, max_tokens, llm_model):
                answer_parts.append(fragment)
                on_chunk(fragment)
            answer = "".join(answer_parts).strip()
    except Exception as error:
        raise RuntimeError(f"Ollama answer generation failed: {error}") from error
    generation_seconds = time.perf_counter() - generation_started
    print(f"[RAG] LLM generation: {generation_seconds:.3f}s")

    answer = _normalise_citations(answer, len(citations))
    # NEW: hard-enforce the requested sentence count on the final answer
    if requested_sentences is not None:
        answer = _trim_to_sentences(answer, requested_sentences)

    used_indexes = sorted({
        int(number) - 1
        for number in re.findall(r"\[(\d+)\]", answer)
        if 1 <= int(number) <= len(citations)
    })
    # Small models often skip the [n] labels. Then keep every source that was in the
    # prompt, so the student still sees where the answer came from and the grader
    # still gets evidence; cited_inline records the miss for the benchmark.
    cited_inline = bool(used_indexes)
    if cited_inline:
        citations = [citations[index] for index in used_indexes]
        accepted_distances = [accepted_distances[index] for index in used_indexes]
        context_parts = [context_parts[index] for index in used_indexes]
    return {
        "answer": answer,
        "citations": citations,
        "cited_inline": cited_inline,
        "context_chunks": len(context_parts),
        "rag_used": True,
        "retrieval_seconds": retrieval_seconds,
        "generation_seconds": generation_seconds,
        "embedding_seconds": embedding_seconds,
        "search_seconds": search_seconds,
        "distances": accepted_distances,
        "evidence": "\n\n".join(context_parts),
        "evidence_chunks": context_parts,
    }


TOPIC_CUES = {
    "What is data science": r"\bwhat is data science\b|\bdefine data science\b|\bdefinition of data science\b|\bpurpose of data science\b|\bdata science (?:is|uses|combines|involves|applies|refers)\b",
    "Similarity and distance measures": r"\bsimilarity\b|\bdistance metric\b|\bdistance measure\b|\bcosine\b|\beuclidean\b|\bmanhattan\b|\bvectors?\b",
    "Python and pandas": r"\bpython\b|\bpandas\b|\bdataframe\b|\bcsv\b",
    "Data preprocessing and missing values": r"\bmissing values?\b|\bimput\w*\b|\bone.hot encod\w*\b|\bdata preprocess\w*\b|\bnormaliz\w*\b|\bstandardiz\w*\b",
    "Exploratory data analysis and visualization": r"\bexploratory data analysis\b|\bvisuali[sz]\w*\b|\bplot\w*\b|\bdistribution\w*\b",
    "Probability and statistics": r"\bprobability\b|\bstatistical?\b|\bhypothesis test\w*\b|\bdistribution\w*\b",
    "Regression": r"\bregression\b|\bcontinuous target\b|\bpredict(?:ing)? numeric\b",
    "Classification": r"\bclassification\b|\bclass labels?\b|\bpredict(?:ing)? categor(?:y|ies|ical)\b",
    "Model evaluation": r"\bmodel evaluation\b|\bprecision\b|\brecall\b|\bf1 score\b|\bconfusion matrix\b|\bcross.validation\b",
    "Clustering": r"\bcluster(?:ing)?\b|\bdbscan\b|\bk.means\b|\blinkage\b",
    "Feature engineering": r"\bfeature engineering\b|\bfeature selection\b|\bfeature extraction\b",
    "Text mining": r"\btext mining\b|\btext classification\b|\btokeniz\w*\b|\btf.idf\b",
}


def _matching_topics(text: str, topic_names: list[str] | None = None) -> list[str]:
    allowed = set(topic_names) if topic_names is not None else set(TOPIC_CUES)
    return [
        name for name, pattern in TOPIC_CUES.items()
        if name in allowed and re.search(pattern, text, re.IGNORECASE)
    ]


def _confident_topic(text: str, topic_names: list[str] | None = None) -> str | None:
    matches = _matching_topics(text, topic_names)
    return matches[0] if len(matches) == 1 else None


def _select_exam_evidence(question: str, reference: dict) -> tuple[str, list[str]]:
    topic = _confident_topic(question)
    chunks = reference.get("evidence_chunks", [])
    citations = reference.get("citations", [])
    if topic is None or not chunks:
        return reference.get("evidence", ""), citations

    selected_chunks = []
    selected_citations = []
    for chunk, citation in zip(chunks, citations):
        content = chunk.split("\n", 1)[-1]
        chunk_topic = _confident_topic(content)
        if chunk_topic is not None and chunk_topic != topic:
            continue
        selected_chunks.append(chunk)
        selected_citations.append(citation)
    return "\n\n".join(selected_chunks), selected_citations


FEEDBACK_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number", "enum": [0, 0.25, 0.5, 0.75, 1]},
        "correct": {"type": "array", "items": {"type": "string"}},
        "missing": {"type": "array", "items": {"type": "string"}},
        "hint": {"type": "string"},
    },
    "required": ["score", "correct", "missing", "hint"],
    "additionalProperties": False,
}


_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "is", "are", "that",
         "it", "for", "on", "with", "as", "by", "from", "this", "be", "was",
         "were", "can", "will", "which", "their", "its"}


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.casefold()) if w not in _STOP}


def _covered(point: str, reference: str, threshold: float) -> bool:
    """True if at least `threshold` of the point's words appear in reference."""
    p, r = _tokens(point), _tokens(reference)
    return bool(p) and len(p & r) / len(p) >= threshold


def _parse_grading_response(response: str, question: str, student_answer: str) -> dict:
    result = json.loads(response)
    if not isinstance(result, dict) or set(result) != {"score", "correct", "missing", "hint"}:
        raise ValueError("Expected score, correct, missing, and hint fields.")
    try:
        score = float(result["score"])
    except (TypeError, ValueError) as error:
        raise ValueError("The grader returned a non-numeric score.") from error
    if score not in {0.0, 0.25, 0.5, 0.75, 1.0}:
        raise ValueError("The grader score must be 0, 0.25, 0.5, 0.75, or 1.")
    for field in ("correct", "missing"):
        if not isinstance(result[field], list) or not all(
            isinstance(point, str) for point in result[field]
        ):
            raise ValueError(f"The grader field '{field}' must be a list of strings.")
    if not isinstance(result["hint"], str):
        raise ValueError("The grader hint must be a string.")

    question_key = re.sub(r"\W+", " ", question).strip().casefold()

    # Keep only "correct" points that are not the question itself
    # and that really appear in the student's answer.
    result["correct"] = [
        point for point in result["correct"]
        if re.sub(r"\W+", " ", point).strip().casefold() != question_key
        and _covered(point, student_answer, 0.5)
    ]

    # Drop "missing" points already covered by a correct point or by the answer.
    correct_text = " ".join(result["correct"])
    result["missing"] = [
        point for point in result["missing"]
        if not _covered(point, correct_text, 0.6)
        and not _covered(point, student_answer, 0.6)
    ]

    # No valid correct point means no credit.
    if not result["correct"]:
        score = 0.0

    result["score"] = score
    return result


def evaluate_student_answer(question: str, student_answer: str, k: int = 4) -> dict:
    """Grade only against retrieved course excerpts relevant to the question."""
    reference = answer_question(question, k=k, strict=True)
    if not reference["rag_used"]:
        return {
            "score": None,
            "correct": [],
            "missing": [],
            "hint": "There is not enough retrieved course evidence to grade this answer.",
            "citations": [],
        }

    evidence, relevant_citations = _select_exam_evidence(question, reference)
    if not evidence:
        return {
            "score": None,
            "correct": [],
            "missing": [],
            "hint": "No retrieved course excerpt clearly matches this question, so it cannot be graded reliably.",
            "citations": [],
        }

    # Removed the strict `_confident_topic` mismatch block that caused the false positive.

    result = grade_with_evidence(question, student_answer, evidence)
    return {**result, "citations": relevant_citations}


def grade_with_evidence(
    question: str,
    student_answer: str,
    evidence: str,
    llm_model: str | None = None,
) -> dict:
    """Score a student answer (0, 0.25, 0.5, 0.75 or 1) against the given evidence.
    The exam page passes retrieved course excerpts; grader validation on public
    datasets (e.g. Mohler) passes the instructor's reference answer in the same slot,
    so both use an identical prompt."""
    prompt = f"""You are grading a student's answer using ONLY the course excerpts below.
Grade only what the question asks. Ignore excerpts unrelated to the question.
Mark an answer off-topic only when it does not address the question at all. Do not mark it off-topic merely because it mentions related supporting concepts, such as probability or statistics in an explanation of data science.
Do not mention concepts absent from the question and its relevant excerpts.
Award credit only for correct, relevant points supported by relevant excerpts.
Use exactly one of these scores: 0, 0.25, 0.5, 0.75, 1.
In correct, list only points the student actually expressed, in concise paraphrases; do not copy the question or whole excerpt.
In missing, list only important question-relevant facts supported by the excerpts that the student did not express.
Never repeat the same point in both lists; do not list the full answer as missing.
Give a one-sentence hint about what to review without giving the full answer.
Return only the required JSON object.

Course excerpts:
{evidence}

Question: {question}
Student answer: {student_answer}
"""
    retry_prompt = (
        prompt
        + "\nYour previous output was invalid. Correct it to match the required JSON schema and return JSON only."
    )
    for attempt in range(2):
        attempt_prompt = prompt if attempt == 0 else retry_prompt
        response = _ollama_generate(
            attempt_prompt,
            max_tokens=400,
            response_format=FEEDBACK_JSON_SCHEMA,
            llm_model=llm_model,
        )
        try:
            return _parse_grading_response(response, question, student_answer)
        except (json.JSONDecodeError, ValueError) as error:
            if attempt == 1:
                raise ValueError(f"The grader returned invalid structured feedback: {error}") from error

    
def classify_topic(question: str, topics: list[tuple[int, str]]) -> int | None:
    """Return a known topic ID selected by the local model, or None."""
    if not topics:
        return None
    topic_names = [name for _, name in topics]
    direct_matches = _matching_topics(question, topic_names)
    if len(direct_matches) == 1:
        selected = direct_matches[0]
        return next(topic_id for topic_id, name in topics if name == selected)
    if len(direct_matches) > 1:
        return None

    prompt = (
        "Pick the ONE topic that best matches the exam question. "
        "If uncertain or if multiple topics are equally relevant, reply NONE.\n"
        f"Topics: {', '.join(topic_names)}\n"
        f"Question: {question}\n"
        "Reply with the topic name exactly as written, or NONE if none fits."
    )
    try:
        response = _ollama_generate(prompt, max_tokens=64)
    except Exception:
        return None
    selected_name = response.strip().strip(" .\"'`")
    if not isinstance(selected_name, str) or selected_name.casefold() == "none":
        return None
    return next(
        (topic_id for topic_id, name in topics if name.casefold() == selected_name.casefold()),
        None,
    )


def answer_exam(exam_text: str, k: int = 4) -> list[dict]:
    """Answer every top-level exercise in an uploaded exam using strict RAG."""
    exercises = [
        re.sub(r"\s+", " ", block).strip()
        for block in re.split(r"(?i)(?=\bEx\s*\d+\s*:)", exam_text)
        if re.match(r"(?i)^Ex\s*\d+\s*:", block.strip())
    ]
    return [
        {"exercise": re.match(r"(?i)Ex\s*\d+", exercise).group(0),
         "question": exercise, "result": answer_question(exercise, k=k, strict=True)}
        for exercise in exercises
    ]
