"""
app.py
------
Step 3 of the pipeline: a simple web UI so you (and recruiters/interviewers)
can actually interact with the project, not just read code.

Run:
    streamlit run src/app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
from rag_pipeline import answer_question, summarize_document, INDEX_DIR

st.set_page_config(page_title="FinDocIQ — Financial Document Intelligence", page_icon="📊")

st.title("📊 FinDocIQ")
st.caption("RAG-powered Q&A and summarization over financial documents (LangChain + FAISS)")

if not INDEX_DIR.exists():
    st.error(
        "No vector index found. Run `python src/ingest.py` first "
        "after adding PDFs to the data/ folder."
    )
    st.stop()

tab1, tab2 = st.tabs(["💬 Ask a Question", "📝 Summarize a Document"])

with tab1:
    st.subheader("Ask about your documents")
    question = st.text_input(
        "Question", placeholder="e.g. What was the reported revenue growth in Q3?"
    )
    k = st.slider("Number of chunks to retrieve", min_value=2, max_value=8, value=4)

    if st.button("Get Answer", type="primary") and question:
        with st.spinner("Retrieving relevant context and generating answer..."):
            try:
                result = answer_question(question, k=k)
                st.markdown("### Answer")
                st.write(result["answer"])

                st.markdown("### Sources used")
                for s in result["sources"]:
                    with st.expander(f"{s['source']} — page {s['page']}"):
                        st.write(s["snippet"])
            except EnvironmentError as e:
                st.error(str(e))

with tab2:
    st.subheader("Summarize a document")
    filename = st.text_input(
        "Exact filename as it appears in data/", placeholder="e.g. quarterly_report.pdf"
    )
    if st.button("Summarize") and filename:
        with st.spinner("Summarizing..."):
            try:
                summary = summarize_document(filename)
                st.markdown("### Summary")
                st.write(summary)
            except EnvironmentError as e:
                st.error(str(e))

st.divider()
st.caption(
    "Built with LangChain, FAISS, Sentence-Transformers, and OpenAI. "
    "Retrieval runs locally; only the final answer generation calls the LLM API."
)
