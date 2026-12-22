import tempfile
from pathlib import Path

import streamlit as st
from sqlalchemy.exc import OperationalError

from agents.tutor import answer_question, split_exam_questions
from app.auth import ensure_bootstrap_admin
from app.database import create_db_and_tables
from app.services.tracking import ensure_default_topics
from app.ui.auth_ui import login_screen, sidebar_user_box
from app.ui.styles import inject_css
from knowledge_base.embed import embed_query
from knowledge_base.loaders import load_pdf
from knowledge_base.vector_store import search

st.set_page_config(page_title="Study Companion", page_icon="🎓", layout="wide")


@st.cache_resource
def _init():
    create_db_and_tables()
    ensure_default_topics()
    ensure_bootstrap_admin()
    return True


try:
    _init()
except OperationalError:
    st.error(
        "Cannot connect to the PostgreSQL database. Check that you are on the "
        "university network or connected to its VPN, and that the database server is available. "
        "Login and account creation require this database."
    )
    st.stop()
except (RuntimeError, ValueError) as error:
    st.error(f"Application setup failed: {error}")
    st.stop()

inject_css()

user = st.session_state.get("user")
if not user:
    login_screen()
    st.stop()

student_pages = [
    st.Page("ui/pages/tutor.py", title="Tutor", icon="💬", default=True),
    st.Page("ui/pages/exam.py", title="Exam practice", icon="📝"),
    st.Page("ui/pages/progress.py", title="My progress", icon="📈"),
]
admin_pages = [
    st.Page("ui/pages/admin_documents.py", title="Course materials", icon="📚"),
    st.Page("ui/pages/admin_users.py", title="Users", icon="👥"),
]

if user["role"] == "admin":
    nav = {"Study": student_pages, "Administration": admin_pages}
else:
    nav = {"Study": student_pages}

page = st.navigation(nav)
sidebar_user_box(user)
page.run()
st.stop()

# ---------------------------------------------------------------- #
# Retrieval quality test — includes all indexed sources
# ---------------------------------------------------------------- #
st.subheader("🔍 Test retrieval")
query = st.text_input("Ask a course question to test semantic search",
                       placeholder="e.g. What is the learning rate?")
k = st.slider("Number of results", 1, 10, 3)

if query:
    with st.spinner("Searching..."):
        q_embedding = embed_query(query)
        results = search(q_embedding, k=k)

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    if not docs:
        st.info("No chunks in the knowledge base yet — upload and process a file first.")
    for text, meta, dist in zip(docs, metas, dists):
        with st.container(border=True):
            source_units = meta.get("source_units", "")
            citation = f" · pages/slides {source_units}" if source_units else ""
            st.caption(f"{meta.get('doc_type', '?')} · {meta.get('topic', 'no topic')} · "
                       f"similarity distance {dist:.3f}{citation}")
            st.write(text)

st.divider()

# ---------------------------------------------------------------- #
# Grounded Tutor — answer with auditable RAG measurements
# ---------------------------------------------------------------- #
st.subheader("Course Tutor (RAG)")
st.caption("Answers use stored course, Wikipedia, book-page, and web-page chunks only.")
tutor_strict = st.checkbox(
    "Strict exam mode: refuse answers without supporting retrieved evidence",
    value=True,
)
tutor_exam_upload = st.file_uploader(
    "Optional exam PDF for evaluation",
    type=["pdf"],
    help="The exam is extracted temporarily for you to read. It is never added to the knowledge base.",
)
if tutor_exam_upload is not None:
    try:
        exam_cache_key = ("exercise-question-split-v4", tutor_exam_upload.name)
        is_new_exam = st.session_state.get("exam_cache_key") != exam_cache_key
        if is_new_exam:
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporary_file:
                    temporary_file.write(tutor_exam_upload.getbuffer())
                    temporary_path = temporary_file.name
                exam_document = load_pdf(temporary_path)
                st.session_state["exam_text"] = "\n\n".join(
                    f"Page {unit.unit_index + 1}: {unit.text}" for unit in exam_document.units
                )
            finally:
                if temporary_path:
                    Path(temporary_path).unlink(missing_ok=True)
        st.success(
            f"Exam loaded for evaluation only: {len(st.session_state.get('exam_text', ''))} characters. "
            "It is not part of RAG."
        )
        if is_new_exam:
            with st.status("Splitting exam questions and answering with RAG...", expanded=True) as exam_status:
                questions = split_exam_questions(st.session_state["exam_text"])
                exam_answers = []
                for question_number, question in enumerate(questions, start=1):
                    exam_status.write(f"Answering question {question_number} of {len(questions)}")
                    try:
                        result = answer_question(question, k=4, strict=True)
                    except Exception as error:
                        exam_answers.append({"question": question, "error": str(error)})
                    else:
                        exam_answers.append({"question": question, "result": result})
                st.session_state["exam_answers"] = exam_answers
                completed_answers = sum(
                    "result" in item for item in st.session_state["exam_answers"]
                )
                if completed_answers:
                    exam_status.update(label="Exam processing finished", state="complete")
                    failed_answers = len(st.session_state["exam_answers"]) - completed_answers
                    if failed_answers:
                        st.warning(f"{failed_answers} question(s) failed; see each question below.")
                else:
                    exam_status.update(label="No exam answers completed", state="error")
                    if not st.session_state["exam_answers"]:
                        st.warning("No questions could be extracted from the PDF text.")
            st.session_state["exam_cache_key"] = exam_cache_key
    except Exception as error:
        st.error(f"Exam processing failed: {error}")

tutor_question = st.text_area(
    "Tutor question",
    placeholder="Copy one exam question here, then ask for an answer based on the indexed material.",
)
tutor_k = st.slider("Tutor context chunks", 1, 10, 4)
if st.session_state.get("exam_answers"):
    st.subheader("Exam responses")
    for question_number, exam_answer in enumerate(st.session_state["exam_answers"], start=1):
        with st.container(border=True):
            st.markdown(f"**Question {question_number}**")
            st.write(exam_answer["question"])
            if "error" in exam_answer:
                st.error(exam_answer["error"])
                continue
            result = exam_answer["result"]
            st.write(result["answer"])
            st.caption(
                f"RAG used: {result['rag_used']} · chunks: {result['context_chunks']} · "
                f"retrieval: {result['retrieval_seconds']:.2f}s · "
                f"generation: {result['generation_seconds']:.2f}s"
            )
            with st.expander("Sources"):
                for citation in result["citations"]:
                    st.write(citation)

if st.button("Answer tutor question", type="primary", disabled=not tutor_question.strip()):
    try:
        answer_placeholder = st.empty()
        streamed_parts = []

        def show_answer_chunk(fragment: str) -> None:
            streamed_parts.append(fragment)
            answer_placeholder.markdown("".join(streamed_parts) + "▌")

        with st.spinner("Retrieving course context and asking Ollama..."):
            tutor_result = answer_question(
                tutor_question,
                k=tutor_k,
                strict=tutor_strict,
                on_chunk=show_answer_chunk,
            )
        answer_placeholder.markdown(tutor_result["answer"])
        st.caption(
            f"embedding: {tutor_result.get('embedding_seconds', 0.0):.2f}s | "
            f"search: {tutor_result.get('search_seconds', tutor_result['retrieval_seconds']):.2f}s | "
            f"RAG used: {tutor_result['rag_used']} · "
            f"chunks: {tutor_result['context_chunks']} · "
            f"retrieval: {tutor_result['retrieval_seconds']:.2f}s · "
            f"generation: {tutor_result['generation_seconds']:.2f}s"
        )
        with st.expander("Sources and evaluation evidence"):
            for citation in tutor_result["citations"]:
                st.write(citation)
            if tutor_result["distances"]:
                st.write({"retrieval_distances": tutor_result["distances"]})
    except Exception as error:
        st.error(f"Tutor failed: {error}")
