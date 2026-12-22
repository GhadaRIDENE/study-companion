import tempfile
from pathlib import Path

import streamlit as st

from app.ui.auth_ui import require_role
from app.ui.styles import page_header
from knowledge_base.loaders import (
    fetch_wikipedia_summary,
    search_open_access_papers,
    search_wikipedia,
)
from knowledge_base.pipeline import ingest_recommendations, process_file
from knowledge_base.vector_store import collection_count, list_documents

require_role("admin")
page_header("📚 Course materials", "Only admins can change the knowledge base.")

uploaded_files = st.file_uploader(
    "Upload course files",
    type=["pdf", "pptx", "ipynb"],
    accept_multiple_files=True,
)
topic = st.text_input("Course topic", placeholder="e.g. Similarity and distance measures")

if st.button("Ingest into Qdrant", type="primary", disabled=not uploaded_files):
    with st.status("Ingesting course files...", expanded=True) as status:
        for uploaded_file in uploaded_files:
            temporary_path = None
            status.write(f"Processing {uploaded_file.name}")
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=Path(uploaded_file.name).suffix,
                    delete=False,
                ) as temporary_file:
                    temporary_file.write(uploaded_file.getbuffer())
                    temporary_path = temporary_file.name
                summary = process_file(
                    temporary_path,
                    topic=topic.strip() or None,
                    progress=status.write,
                    source_name=uploaded_file.name,
                )
                st.success(
                    f"{uploaded_file.name}: {summary['documents']} document(s), "
                    f"{summary['chunks']} chunks indexed."
                )
            except Exception as error:
                st.error(f"Could not ingest {uploaded_file.name}: {error}")
            finally:
                if temporary_path:
                    Path(temporary_path).unlink(missing_ok=True)
        status.update(label="Ingestion finished", state="complete")

st.divider()
st.subheader("Add web sources")
st.caption("Search Wikipedia or OpenAlex, then select results to add to the same knowledge base.")

web_query = st.text_input(
    "Search topic",
    key="web_source_query",
    placeholder="e.g. cosine similarity",
)
wiki_column, openalex_column = st.columns(2)

with wiki_column:
    if st.button("Search Wikipedia", disabled=not web_query.strip(), use_container_width=True):
        try:
            st.session_state["wikipedia_results"] = search_wikipedia(web_query)
        except Exception as error:
            st.error(f"Wikipedia search failed: {error}")

with openalex_column:
    if st.button("Search OpenAlex", disabled=not web_query.strip(), use_container_width=True):
        try:
            st.session_state["openalex_results"] = search_open_access_papers(web_query)
        except Exception as error:
            st.error(f"OpenAlex search failed: {error}")


def add_selected_sources(source: str, results: list, selected_indexes: list[int]) -> None:
    """Fetch selected source data where needed and add it through the shared pipeline."""
    if not selected_indexes:
        st.warning(f"Select at least one {source} result first.")
        return
    try:
        with st.status(f"Adding {source} source(s)...", expanded=True) as status:
            selected = [results[index] for index in selected_indexes]
            if source == "Wikipedia":
                status.write("Fetching article summaries...")
                selected = [fetch_wikipedia_summary(result.title) for result in selected]
            summary = ingest_recommendations(
                selected,
                topic=topic.strip() or web_query.strip() or None,
                progress=status.write,
            )
            status.update(label="Web sources added", state="complete")
        st.success(f"Added {summary['added']} source(s) as {summary['chunks']} chunk(s).")
    except Exception as error:
        st.error(f"Could not add {source} sources: {error}")


source_tabs = st.tabs(["Wikipedia", "OpenAlex"])
with source_tabs[0]:
    wikipedia_results = st.session_state.get("wikipedia_results", [])
    if wikipedia_results:
        wiki_selected = st.multiselect(
            "Wikipedia articles",
            options=list(range(len(wikipedia_results))),
            format_func=lambda index: wikipedia_results[index].title,
            key="selected_wikipedia_results",
        )
        if st.button("Fetch and add selected Wikipedia articles", key="add_wikipedia"):
            add_selected_sources("Wikipedia", wikipedia_results, wiki_selected)
    else:
        st.info("Search Wikipedia to see articles you can add.")

with source_tabs[1]:
    openalex_results = st.session_state.get("openalex_results", [])
    if openalex_results:
        openalex_selected = st.multiselect(
            "Open-access papers",
            options=list(range(len(openalex_results))),
            format_func=lambda index: (
                f"{openalex_results[index].title} "
                f"({openalex_results[index].published_year or 'year unknown'})"
            ),
            key="selected_openalex_results",
        )
        if st.button("Add selected OpenAlex papers", key="add_openalex"):
            add_selected_sources("OpenAlex", openalex_results, openalex_selected)
    else:
        st.info("Search OpenAlex to see open-access papers you can add.")

st.subheader("Indexed documents")
try:
    indexed_documents = list_documents()
    st.caption(f"{collection_count()} chunks in the Qdrant collection")
    if indexed_documents:
        st.dataframe(indexed_documents, hide_index=True, use_container_width=True)
    else:
        st.info("No course documents have been indexed yet.")
except Exception as error:
    st.error(f"Could not load the Qdrant document list: {error}")
