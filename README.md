# FinDocIQ — Financial Document Intelligence & RAG Assistant

A Retrieval-Augmented Generation (RAG) system that lets you ask natural-language
questions about financial PDFs (10-Ks, earnings reports, market research) and
get grounded answers with source citations, plus document summarization.

**Stack:** Python, LangChain, FAISS, Sentence-Transformers, OpenAI GPT-4o-mini, Streamlit

This matches the RAG/LangChain/FAISS skills already on your resume — build this
once, and you have a real, demoable project with real code you wrote and can
explain in an interview.

---

## What you'll have at the end

- A working web app where you upload financial PDFs and ask it questions
- Answers grounded in the actual document text (not hallucinated), with the
  source page shown
- A one-click summarization feature
- A public GitHub repo you can link on your resume/LinkedIn

---

## Step 1 — Prerequisites

- Python 3.10+ installed (`python3 --version` to check)
- An OpenAI API account with a small amount of credit ($5 is plenty for testing)
  → https://platform.openai.com/api-keys
- Git installed (`git --version` to check)

---

## Step 2 — Get the project files

You already have them (this folder). If you want it in GitHub from the start:

```bash
cd findociq
git init
git add .
git commit -m "Initial commit: FinDocIQ RAG project"
```

(We'll push to GitHub in Step 8.)

---

## Step 3 — Create a virtual environment

Keeps this project's packages separate from everything else on your machine.

```bash
cd findociq
python3 -m venv venv

# Activate it:
# macOS/Linux:
source venv/bin/activate
# Windows:
venv\Scripts\activate
```

You'll know it worked because your terminal prompt will show `(venv)`.

---

## Step 4 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs LangChain, FAISS, Sentence-Transformers, Streamlit, and related
libraries. It may take a few minutes the first time (downloads ~1-2GB, mostly
the embedding model dependencies).

---

## Step 5 — Add your OpenAI API key

```bash
cp .env.example .env
```

Open `.env` in any text editor and replace the placeholder with your real key:

```
OPENAI_API_KEY=sk-...your real key...
```

**Never commit your real `.env` file to GitHub.** A `.gitignore` is included
so this won't happen by accident.

---

## Step 6 — Add sample documents

Download 2-3 real financial PDFs and drop them in the `data/` folder. Good
free sources:

- SEC EDGAR (10-Ks, 10-Qs for any public company): https://www.sec.gov/edgar/search/
- Any public company's investor relations page (earnings report PDFs)

Example: search "Apple 10-K" on SEC EDGAR, download the PDF, save it into `data/`.

---

## Step 7 — Run the pipeline

**7a. Build the vector index** (reads your PDFs, chunks them, embeds them):

```bash
python src/ingest.py
```

You should see output like:
```
Loading apple_10k.pdf ...
Loaded 84 pages from 1 PDF(s).
Split into 210 chunks.
Loading embedding model: sentence-transformers/all-MiniLM-L6-v2 ...
Embedding chunks and building FAISS index ...
Vector store saved to .../vector_store
```

**7b. Launch the app:**

```bash
streamlit run src/app.py
```

This opens a browser window. Try asking something like:
*"What was the revenue growth mentioned in the report?"*

You'll get an answer plus which page(s) it came from.

---

## Step 8 — Push to GitHub

```bash
# Create a new repo on github.com first, then:
git remote add origin https://github.com/YOUR_USERNAME/findociq.git
git branch -M main
git push -u origin main
```

Add a screenshot of the running app to your README before pushing — recruiters
look at repos for ~10 seconds, a screenshot does more than paragraphs of text.

---

## Step 9 — (Optional) Deploy it publicly

Streamlit Community Cloud is free and takes ~5 minutes:
https://streamlit.io/cloud

1. Connect your GitHub repo
2. Set `src/app.py` as the entry point
3. Add `OPENAI_API_KEY` as a secret in the Streamlit Cloud dashboard
4. Deploy — you get a public URL to put directly on your resume

---

## Step 10 — How to talk about this on your resume / in interviews

Once you've actually built and run this, an honest resume bullet could read:

> "Built a RAG-based financial document Q&A system using LangChain, FAISS, and
> OpenAI, enabling natural-language queries over 10-K filings with source-grounded
> answers; deployed via Streamlit."

Be ready to explain, in your own words:
- Why chunking matters (context window limits, retrieval precision)
- Why you used embeddings + vector search instead of just sending the whole
  document to the LLM (cost, accuracy, context limits)
- What "grounding" means and why the prompt template tells the model to only
  use retrieved context
- A limitation you'd improve (e.g., no re-ranking, no evaluation harness yet)

That last point — an honest limitation — signals seniority more than a list
of buzzwords does.

---

## Step 11 — Ideas to extend it (good for a v2 commit / interview talking point)

- Add `RAGAS` or a simple precision@k eval script to measure retrieval quality
- Swap FAISS for Pinecone (cloud-hosted) to show cloud vector DB experience
- Add a simple drift check: re-run a fixed eval question set weekly, alert if
  answer quality drops
- Containerize with Docker (`Dockerfile` + `docker-compose.yml`)
- Add authentication if you deploy it publicly

---

## Project structure

```
findociq/
├── README.md              ← this file
├── requirements.txt
├── .env.example
├── data/                   ← put your PDFs here
├── vector_store/           ← generated by ingest.py (don't commit this)
└── src/
    ├── ingest.py           ← Step 1: PDF → chunks → embeddings → FAISS index
    ├── rag_pipeline.py     ← Step 2: retrieval + LLM answer generation
    └── app.py              ← Step 3: Streamlit web UI
```

---

## Troubleshooting

- **"No PDFs found in data/"** → you need to add at least one `.pdf` file to `data/` before running `ingest.py`.
- **"OPENAI_API_KEY not set"** → check your `.env` file exists and has a real key, not the placeholder.
- **Slow first run** → the embedding model (~90MB) downloads once and is cached after that.
- **Torch/CUDA errors on install** → if you don't have a GPU, that's fine, everything runs on CPU by default with these package versions.
