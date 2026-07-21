"""
ingest.py
---------
Step 1 of the pipeline: turn raw PDF documents into a searchable vector index.

What it does:
1. Loads every PDF in the data/ folder
2. Splits each document into overlapping text chunks
3. Converts chunks into embeddings (numeric vectors) using a free local model
4. Stores those vectors in a FAISS index on disk

Run:
    python src/ingest.py
"""

import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INDEX_DIR = Path(__file__).resolve().parent.parent / "vector_store"

# Free, local embedding model — no API key needed for this step.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000       # characters per chunk
CHUNK_OVERLAP = 150     # overlap so context isn't lost at chunk boundaries


def load_documents():
    """Load every PDF found in the data/ directory."""
    pdf_files = list(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDFs found in {DATA_DIR}. Add at least one .pdf file and re-run."
        )

    all_docs = []
    for pdf_path in pdf_files:
        print(f"Loading {pdf_path.name} ...")
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()  # one Document per page, with page metadata
        for d in docs:
            d.metadata["source"] = pdf_path.name
        all_docs.extend(docs)

    print(f"Loaded {len(all_docs)} pages from {len(pdf_files)} PDF(s).")
    return all_docs


def split_documents(documents):
    """Break long documents into overlapping chunks suited for retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")
    return chunks


def build_vector_store(chunks):
    """Embed chunks and persist them to a local FAISS index."""
    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME} (first run downloads it) ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    print("Embedding chunks and building FAISS index ...")
    vector_store = FAISS.from_documents(chunks, embeddings)

    INDEX_DIR.mkdir(exist_ok=True)
    vector_store.save_local(str(INDEX_DIR))
    print(f"Vector store saved to {INDEX_DIR}")


def main():
    documents = load_documents()
    chunks = split_documents(documents)
    build_vector_store(chunks)
    print("\nIngestion complete. You can now run: streamlit run src/app.py")


if __name__ == "__main__":
    main()
