import time

import streamlit as st

from agents.tutor import answer_question
from app.services.tracking import log_message, start_conversation
from app.ui.styles import page_header

page_header("💬 Course Tutor", "Answers come from your course materials, with sources.")
user = st.session_state["user"]

if "chat" not in st.session_state:
    st.session_state.chat = []
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

with st.sidebar:
    if st.button("🗑️ New conversation", use_container_width=True):
        st.session_state.chat = []
        st.session_state.conversation_id = None
        st.rerun()

for message in st.session_state.chat:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("metrics"):
            metrics = message["metrics"]
            st.caption(
                f"Embedding {metrics['embedding_seconds']:.2f}s | "
                f"search {metrics['search_seconds']:.2f}s | "
                f"generation {metrics['generation_seconds']:.2f}s | "
                f"total {metrics['total_seconds']:.2f}s"
            )
        if message.get("sources"):
            with st.expander("Course sources used"):
                for source in message["sources"]:
                    st.write(source.get("citation", "Source"))

if question := st.chat_input("Ask a question about the course..."):
    st.session_state.chat.append({"role": "user", "content": question})
    try:
        if st.session_state.conversation_id is None:
            st.session_state.conversation_id = start_conversation(user["id"])
        conversation_id = st.session_state.conversation_id
        log_message(conversation_id, "user", question)
    except Exception as error:
        st.error(f"Could not save this conversation: {error}")
        st.stop()

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        streamed_parts = []

        def show_answer_chunk(fragment: str) -> None:
            streamed_parts.append(fragment)
            answer_placeholder.markdown("".join(streamed_parts) + "▌")

        with st.spinner("Searching the course materials..."):
            started = time.perf_counter()
            try:
                result = answer_question(question, on_chunk=show_answer_chunk)
            except Exception as error:
                st.error(f"Tutor failed: {error}")
                st.stop()
            latency_ms = round((time.perf_counter() - started) * 1000)
        citations = [
            {"citation": citation, "distance": result["distances"][index]}
            for index, citation in enumerate(result["citations"])
            if index < len(result["distances"])
        ]
        answer_placeholder.markdown(result["answer"])
        if citations:
            with st.expander("Course sources used"):
                for source in citations:
                    st.write(source["citation"])
        metrics = {
            "embedding_seconds": result.get("embedding_seconds", 0.0),
            "search_seconds": result.get("search_seconds", result["retrieval_seconds"]),
            "generation_seconds": result.get("generation_seconds", 0.0),
            "total_seconds": latency_ms / 1000,
        }
        st.caption(
            f"Embedding {metrics['embedding_seconds']:.2f}s | "
            f"search {metrics['search_seconds']:.2f}s | "
            f"generation {metrics['generation_seconds']:.2f}s | "
            f"total {metrics['total_seconds']:.2f}s"
        )
        st.caption(f"Retrieved in {result['retrieval_seconds']:.2f}s · total {latency_ms} ms")
        try:
            log_message(
                conversation_id,
                "assistant",
                result["answer"],
                sources=citations,
                latency_ms=latency_ms,
            )
        except Exception as error:
            st.error(f"Answer generated but could not be saved: {error}")
    st.session_state.chat.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": citations,
        "metrics": metrics,
    })
    st.rerun()
