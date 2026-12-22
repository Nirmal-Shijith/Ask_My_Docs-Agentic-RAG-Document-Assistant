# AskMyDocs — Agentic RAG Document Assistant

A local desktop application for querying PDF, DOCX, HTML, and TXT documents using hybrid retrieval (Qdrant vector search + Whoosh full-text index), cross-encoder reranking, and a local Ollama LLM with source citations.

## Prerequisites

- **Python** 3.11+
- **Docker Desktop** (for running Qdrant locally)
- **Ollama** installed locally with the default model pulled:
  ```bash
  ollama pull llama3.1
  ```

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Update `.env` if you use a custom Qdrant URL, collection name, or Ollama model.

4. Start Qdrant:
   ```bash
   docker compose up -d
   ```

## Usage

1. Launch the desktop UI:
   ```bash
   python -m app.ui.main_window
   ```
2. Click **Add Files** or **Add Folder** to select documents (`.pdf`, `.docx`, `.html`, `.htm`, `.txt`).
3. Click **Ingest Documents** to parse, chunk, and build both the Qdrant and Whoosh indexes.
4. Enter a question in the search bar and press **Enter** or click the arrow button.
5. Click any **Source [n]** button under the answer to inspect the cited chunk.
6. When finished, stop Qdrant:
   ```bash
   docker compose down
   ```

## CLI Indexing Scripts

You can also rebuild indexes from the command line:

```bash
python rebuild_all.py data/raw_docs/sample2.pdf
python build_bm25.py data/raw_docs/sample2.pdf
```

## Project Structure

```text
app/
  agent/        # Agentic query loop, intent/expansion/rewrite/validation helpers
  chunking/     # Text preprocessing and token-based document chunking
  embeddings/   # BAAI/bge-large-en-v1.5 embedding wrapper
  ingest/       # File loader and PDF/DOCX/HTML/TXT parsers
  llm/          # Prompt building, Ollama client, and answer pipelines
  reranker/     # Cross-encoder reranker (ms-marco-MiniLM-L-6-v2)
  retrieval/    # Whoosh index, Qdrant vector search, and hybrid search
  ui/           # PyQt5 desktop interface
  vectorstore/  # Qdrant collection management and chunk indexing
build_bm25.py   # Rebuild local Whoosh index for a document
rebuild_all.py  # Rebuild both Whoosh and Qdrant indexes for a document
```
