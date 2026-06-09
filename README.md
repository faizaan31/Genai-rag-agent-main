# Agentic RAG Document Assistant

Production-grade Retrieval-Augmented Generation system with a LangGraph agentic loop, hybrid BM25+FAISS retrieval, cross-encoder reranking, Corrective RAG (query rewriting), web search fallback, RAGAs evaluation pipeline, FastAPI backend, and Docker deployment.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.4-FF6B35?style=flat)](https://langchain-ai.github.io/langgraph/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)](https://docker.com)
[![RAGAs](https://img.shields.io/badge/Evaluated-RAGAs-4CAF50?style=flat)](https://docs.ragas.io)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat)](LICENSE)

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Troubleshooting](#troubleshooting)
- [Running with Docker](#running-with-docker)
- [CI/CD Pipeline](#cicd-pipeline)
- [License](#license)

---

## Overview

This project goes beyond a basic RAG chatbot. It implements a full agentic decision loop using LangGraph — the system reasons about what to do with each query rather than blindly retrieving and generating.

**Key capabilities:**

- **Hybrid retrieval** — dense FAISS vector search + sparse BM25 keyword search, fused via Reciprocal Rank Fusion (RRF)
- **Cross-encoder reranking** — retrieve top-20 candidates, rerank to top-5 with `ms-marco-MiniLM`
- **Corrective RAG** — rewrites the query and retries when retrieved chunks fail relevance grading (up to 2 times)
- **Smart routing** — when a document index exists, queries are routed to retrieval automatically (small talk excepted)
- **Web search fallback** — optional Tavily web search when documents are insufficient after retries
- **Conversation memory** — multi-turn chat history passed through the API and agent
- **Quantified evaluation** — RAGAs metrics with a CI quality gate

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────┐
│   route_query   │  ← Index exists → documents; else LLM decides
└────────┬────────┘
         │
    ┌────┴──────┐
    │           │
    ▼           ▼
retrieve    generate (LLM-only path)
    │
    ▼
┌──────────────────────┐
│  Hybrid Search       │  ← FAISS dense + BM25 sparse + RRF fusion
│  Cross-encoder rerank│  ← ms-marco-MiniLM reranker
└──────────┬───────────┘
           │
           ▼
    grade_documents      ← LLM judges chunk relevance (batched)
           │
     ┌─────┴──────┐
     │            │
     ▼            ▼
 generate    rewrite_query  ← Corrective RAG: rewrites bad queries
                 │
                 ▼ (after 2 rewrites)
            web_search       ← Tavily fallback (optional; skipped if no API key)
                 │
                 ▼
             generate
                 │
                 ▼
            Final Answer + Citations [Source, Page X]
```

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Agent Orchestration | LangGraph 0.4 | Stateful agentic graph with conditional routing |
| Embedding Model | BAAI/bge-m3 | Multilingual embeddings (1024-dim) |
| Dense Retrieval | FAISS | Fast vector similarity search |
| Sparse Retrieval | BM25 (rank_bm25) | Keyword-based retrieval |
| Result Fusion | Reciprocal Rank Fusion | Combines dense + sparse rankings |
| Reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 | 2-stage relevance reranking |
| LLM | Ollama (llama3.2) | Local, privacy-preserving inference |
| Web Fallback | Tavily Search API | Live web search when docs are insufficient |
| API Layer | FastAPI | REST API with Pydantic validation |
| Frontend | Streamlit | Interactive chat UI |
| Evaluation | RAGAs | Faithfulness, relevancy, precision, recall |
| Containerisation | Docker + docker-compose | Reproducible deployment |
| CI/CD | GitHub Actions | Automated evaluation on every push |
| Observability | Loguru | Structured logging with request tracing |

---

## Project Structure

```
.
├── app/
│   ├── agent.py          # LangGraph Corrective RAG agent graph
│   ├── api.py            # FastAPI endpoints
│   └── main.py           # Streamlit chat UI
├── embeddings/
│   └── embedder.py       # BGE-M3 embeddings + cross-encoder reranker
├── ingestion/
│   └── ingest.py         # PDF and .txt loading, chunking, indexing
├── vectorstore/
│   ├── store.py          # Hybrid BM25+FAISS search with RRF fusion
│   └── index/            # Persisted index (auto-generated)
├── evaluation/
│   └── evaluate.py       # RAGAs evaluation suite
├── data/
│   └── sample_report.txt # Sample document for quick start and CI
├── .github/workflows/
│   └── evaluate.yml      # CI quality gate
├── Dockerfile
├── docker-compose.yml
├── .env.example          # Environment variable template
├── .gitignore
├── LICENSE
└── requirements.txt
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) installed and **running** locally (`ollama serve` or the desktop app)
- *(Optional)* A free [Tavily API key](https://tavily.com) for web-search fallback only

### 1. Clone and install

```bash
git clone https://github.com/faizaan31/Genai-rag-agent.git
cd Genai-rag-agent
python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set up environment variables

```bash
cp .env.example .env
# Optional: set TAVILY_API_KEY for web-search fallback
```

The app starts without a Tavily key. Web search is only used as a last resort after query rewriting fails.

### 3. Pull the LLM model

```bash
ollama pull llama3.2
```

### 4. Index documents

A sample document is included at `data/sample_report.txt`. Add your own PDFs or `.txt` files to `data/`, then run:

```bash
python -m ingestion.ingest
```

### 5. Start the API and UI

```bash
# Terminal 1 — FastAPI backend
uvicorn app.api:app --port 8000 --reload

# Terminal 2 — Streamlit UI
streamlit run app/main.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### 6. Verify it works

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What embedding model is used for dense retrieval?"}'
```

The first query after startup may take 10–20 seconds while embedding and reranker models load into memory. Subsequent queries are faster.

---

## Configuration

Copy `.env.example` to `.env` and adjust as needed:

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OLLAMA_MODEL` | No | `llama3.2` | Ollama model name for routing, grading, and generation |
| `OLLAMA_BASE_URL` | No | `http://localhost:11434` | Ollama API URL. Use `http://host.docker.internal:11434` in Docker |
| `TAVILY_API_KEY` | No | — | Enables Tavily web-search fallback. App runs without it |

**Routing behaviour:** when `vectorstore/index/` exists, non–small-talk queries are sent to document retrieval automatically. Without an index, the LLM decides between document lookup and direct generation.

---

## API Reference

### `GET /health`

Liveness probe. Returns `{"status": "ok"}`.

### `POST /ingest`

Upload a PDF or `.txt` file and rebuild the index.

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@your_document.pdf"
```

Response:

```json
{"status": "indexed", "filename": "your_document.pdf", "chunks": 142}
```

### `POST /query`

Ask a question. Supports optional conversation history for multi-turn Q&A.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What retrieval methodology does the system use?",
    "history": [
      {"role": "user", "content": "Tell me about this project."},
      {"role": "assistant", "content": "It is an agentic RAG document assistant."}
    ]
  }'
```

Response:

```json
{
  "answer": "The system uses hybrid FAISS + BM25 retrieval... [Source: sample_report.txt, Page 1]",
  "sources": [{"text": "...", "source": "sample_report.txt", "page": 1}],
  "rewrite_count": 0,
  "used_web": false,
  "latency_ms": 1243
}
```

### `GET /metrics`

Returns latest RAGAs evaluation scores.

---

## Running with Docker

```bash
docker-compose up --build
```

- API: `http://localhost:8000`
- UI: `http://localhost:8501`
- API docs: `http://localhost:8000/docs`

Ollama must be running on the host. The API container connects via `host.docker.internal:11434` (set via `OLLAMA_BASE_URL` in `.env` or `docker-compose.yml`).

`TAVILY_API_KEY` is optional for Docker as well — omit it to run without web-search fallback.

---

## CI/CD Pipeline

Every push to `main` triggers a GitHub Actions workflow that:

1. Installs dependencies
2. Pulls a lightweight Ollama model (`llama3.2:1b`)
3. Indexes `data/sample_report.txt`
4. Runs the RAGAs evaluation suite
5. Fails if `faithfulness < 0.70`
6. Uploads scores as a build artifact

Regenerate scores locally:

```bash
python -m evaluation.evaluate
```

For CI web-search fallback (optional), add a repository secret:

`Settings → Secrets and variables → Actions → New repository secret`

| Secret | Value |
|--------|-------|
| `TAVILY_API_KEY` | Your key from [tavily.com](https://tavily.com) |

CI runs without this secret; web search is skipped when the key is absent.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `[Errno 61] Connection refused` on `/query` | Start Ollama (`ollama serve` or open the desktop app), then confirm `curl http://localhost:11434/api/tags` works |
| `No index found` on `/query` | Run `python -m ingestion.ingest` or upload a file via `POST /ingest` |
| Answers ignore your documents | Ensure the index exists (`vectorstore/index/`) and re-run ingestion after adding files |
| API won't start (Tavily error) | `TAVILY_API_KEY` is optional — leave it unset in `.env` to run without web search |
| First query is slow | Expected — BGE-M3 and the cross-encoder load on first retrieval (~10–20 s) |
| Port 8000 already in use | Stop the other process: `lsof -ti:8000 \| xargs kill` |

---

## Roadmap

- [ ] LLM fine-tuning with LoRA/QLoRA on domain-specific documents
- [ ] Multi-document cross-referencing
- [ ] Cloud deployment (GCP Cloud Run)
- [ ] Streaming responses via Server-Sent Events
- [ ] Support for DOCX, CSV, and web URL ingestion

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

Maintained by [Faizaan Khan](https://github.com/faizaan31).
