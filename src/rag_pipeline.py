"""
rag_pipeline.py
----------------
Step 2 of the pipeline: answer questions and summarize using
Retrieval-Augmented Generation (RAG) on top of the FAISS index
built by ingest.py.

How RAG works here:
1. User asks a question
2. We embed the question and retrieve the most similar chunks from FAISS
3. We pass those chunks + the question to an LLM as context
4. The LLM answers using ONLY that retrieved context (reduces hallucination)

This uses Groq (https://console.groq.com) for the LLM step — it has a free
tier with no credit card required, so the whole project runs at zero cost.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()  # reads GROQ_API_KEY from a local .env file

INDEX_DIR = Path(__file__).resolve().parent.parent / "vector_store"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "llama-3.3-70b-versatile"

RAG_PROMPT_TEMPLATE = """You are a financial document analyst assistant.
Answer the question using ONLY the context below. If the answer is not
in the context, say "I don't have enough information in the provided
documents to answer that."

Context:
{context}

Question: {question}

Answer (be concise and cite specific figures where relevant):"""


def load_vector_store():
    if not INDEX_DIR.exists():
        raise FileNotFoundError(
            "No vector store found. Run 'python src/ingest.py' first."
        )
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return FAISS.load_local(
        str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
    )


def build_qa_chain(k=4):
    """
    Build a retrieval QA chain.
    k = number of chunks retrieved per question (higher = more context, slower/costlier)
    """
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError(
            "GROQ_API_KEY not set. Create a .env file (see .env.example) "
            "or export it in your shell before running. Get a free key at "
            "https://console.groq.com/keys"
        )

    vector_store = load_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": k})

    llm = ChatGroq(model=LLM_MODEL_NAME, temperature=0)

    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )
    return qa_chain


def answer_question(question: str, k: int = 4):
    """Ask a question and get an answer + the source chunks used."""
    qa_chain = build_qa_chain(k=k)
    result = qa_chain.invoke({"query": question})
    return {
        "answer": result["result"],
        "sources": [
            {
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", "?"),
                "snippet": doc.page_content[:200] + "...",
            }
            for doc in result["source_documents"]
        ],
    }


def summarize_document(source_filename: str, num_chunks: int = 8):
    """
    Summarize a specific document by pulling its top chunks and asking
    the LLM to synthesize a summary. Simple but effective for short reports.
    """
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError("GROQ_API_KEY not set.")

    vector_store = load_vector_store()
    all_docs = vector_store.similarity_search(
        source_filename, k=num_chunks, filter={"source": source_filename}
    )
    combined_text = "\n\n".join(d.page_content for d in all_docs)

    llm = ChatGroq(model=LLM_MODEL_NAME, temperature=0)
    prompt = (
        "Summarize the following financial document excerpt in 5 concise "
        "bullet points, focused on key figures, risks, and takeaways:\n\n"
        f"{combined_text}"
    )
    response = llm.invoke(prompt)
    return response.content


if __name__ == "__main__":
    # Quick manual test from the command line
    q = input("Ask a question about your documents: ")
    result = answer_question(q)
    print("\nANSWER:\n", result["answer"])
    print("\nSOURCES:")
    for s in result["sources"]:
        print(f"  - {s['source']} (page {s['page']})")
