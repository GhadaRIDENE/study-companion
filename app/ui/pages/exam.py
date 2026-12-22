import tempfile
from pathlib import Path

import streamlit as st

from agents.tutor import classify_topic, evaluate_student_answer, split_exam_questions
from app.services.tracking import get_topics, log_exam_attempt, log_feedback
from app.ui.styles import page_header
from knowledge_base.loaders import load_pdf

page_header("📝 Exam practice", "Upload an exam or answer questions and get feedback.")
user = st.session_state["user"]


topics = get_topics()


def evaluate_and_save(question: str, answer: str) -> dict:
    result = evaluate_student_answer(question, answer)
    if result["score"] is None:
        return {**result, "topic_name": None, "saved": False}
    topic_id = classify_topic(question, topics)
    feedback_message_id = log_exam_attempt(
        user["id"],
        topic_id,
        question,
        answer,
        result["score"],
        {key: result[key] for key in ("score", "correct", "missing", "hint")},
        sources=[{"citation": citation} for citation in result["citations"]],
    )
    topic_name = dict(topics).get(topic_id)
    return {
        **result,
        "topic_name": topic_name,
        "feedback_message_id": feedback_message_id,
        "saved": True,
    }


def show_result(result: dict, key: str) -> None:
    if result.get("error"):
        st.error(result["error"])
        return
    if result["score"] is None:
        st.warning(result["hint"])
        return
    st.metric("Score", f"{result['score'] * 100:.0f}%")
    st.markdown("**✅ What you got right**")
    if result["correct"]:
        st.markdown("\n".join(f"- {point}" for point in result["correct"]))
    else:
        st.write("No clearly supported points yet.")
    st.markdown("**❌ What's missing**")
    if result["missing"]:
        st.markdown("\n".join(f"- {point}" for point in result["missing"]))
    else:
        st.write("No important points are missing.")
    st.markdown(f"**💡 Hint:** {result['hint']}")
    if result["topic_name"]:
        st.caption(f"Topic: {result['topic_name']} · saved to progress")
    else:
        st.caption("Attempt saved; no topic was confidently classified, so mastery was not updated.")
    if result["citations"]:
        with st.expander("Course sources used"):
            for citation in result["citations"]:
                st.write(citation)
    rating = st.feedback("thumbs", key=f"grader-feedback-{key}")
    if rating is not None:
        try:
            log_feedback(
                result["feedback_message_id"],
                user["id"],
                1 if rating == 1 else -1,
            )
            st.caption("Thanks, your feedback was recorded.")
        except Exception as error:
            st.error(f"Could not save grader feedback: {error}")


tab_upload, tab_manual = st.tabs(["📄 From an exam PDF", "✍️ Single question"])

with tab_upload:
    exam_file = st.file_uploader("Upload an exam (PDF)", type=["pdf"])
    if exam_file:
        file_key = (exam_file.name, exam_file.size)
        if st.session_state.get("exam_file_key") != file_key:
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporary_file:
                    temporary_file.write(exam_file.getbuffer())
                    temporary_path = temporary_file.name
                document = load_pdf(temporary_path)
                exam_text = "\n\n".join(unit.text for unit in document.units)
                st.session_state.exam_questions = split_exam_questions(exam_text)
                st.session_state.exam_file_key = file_key
                st.session_state.exam_results = []
            except Exception as error:
                st.error(f"Could not read exam PDF: {error}")
                st.session_state.exam_questions = []
            finally:
                if temporary_path:
                    Path(temporary_path).unlink(missing_ok=True)

        questions = st.session_state.get("exam_questions", [])
        if questions:
            answers = [
                st.text_area(question, key=f"exam-answer-{index}", height=100)
                for index, question in enumerate(questions)
            ]
            if st.button("Evaluate answered questions", type="primary"):
                results = []
                with st.status("Evaluating exam answers...", expanded=True) as status:
                    for index, (question, answer) in enumerate(zip(questions, answers), start=1):
                        if not answer.strip():
                            continue
                        status.write(f"Evaluating question {index} of {len(questions)}")
                        try:
                            results.append(evaluate_and_save(question, answer))
                        except Exception as error:
                            results.append({"error": str(error)})
                    status.update(label="Exam evaluation finished", state="complete")
                st.session_state.exam_results = results
            for index, result in enumerate(st.session_state.get("exam_results", []), start=1):
                with st.container(border=True):
                    st.markdown(f"**Evaluation {index}**")
                    show_result(result, f"uploaded-{index}")

with tab_manual:
    question = st.text_area("Question", height=100)
    answer = st.text_area("Your answer", height=160)
    if st.button("Evaluate", type="primary", disabled=not (question and answer)):
        with st.spinner("Evaluating..."):
            try:
                st.session_state.manual_exam_result = evaluate_and_save(question, answer)
                st.session_state.manual_exam_key = (question, answer)
            except Exception as error:
                st.session_state.manual_exam_result = {"error": str(error)}
                st.session_state.manual_exam_key = (question, answer)
    if st.session_state.get("manual_exam_key") == (question, answer):
        show_result(st.session_state.manual_exam_result, "manual")
