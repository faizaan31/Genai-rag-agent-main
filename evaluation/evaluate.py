"""
evaluation/evaluate.py
──────────────────────
Runs RAGAs evaluation on your RAG pipeline and saves scores to
evaluation/latest_scores.json (served by GET /metrics).

Usage:
    python -m evaluation.evaluate

Requires Ollama running (see OLLAMA_MODEL / OLLAMA_BASE_URL in .env).
TAVILY_API_KEY is optional.

What it measures
────────────────
  faithfulness      — does the answer stick to the retrieved context?
  answer_relevancy  — is the answer relevant to the question?
  context_precision — are the retrieved chunks actually useful?
  context_recall    — are all necessary facts retrieved?

Add your own test questions to EVAL_DATASET below.
"""

from __future__ import annotations
import json
import os
from pathlib import Path

from datasets import Dataset
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from loguru import logger
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from app.agent import ask

load_dotenv()

SCORES_FILE = Path("evaluation/latest_scores.json")
SCORES_FILE.parent.mkdir(exist_ok=True)

# ── Wrap local Ollama as the RAGAs judge LLM ──────────────────────────────
# RAGAs 0.2+ requires an explicit LLM for judge-based metrics.
# We reuse the same Ollama model already running locally.
_ollama = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "llama3.2"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0,
)
RAGAS_LLM = LangchainLLMWrapper(_ollama)

# Apply the LLM to metrics that need a judge
for _metric in (faithfulness, answer_relevancy, context_precision, context_recall):
    _metric.llm = RAGAS_LLM  # type: ignore[attr-defined]

# Questions aligned with data/sample_report.txt (shipped for CI and local eval).
EVAL_DATASET = [
    {
        "question":     "What is the main topic of the document?",
        "ground_truth": "A production-grade Agentic RAG system for document Q&A with hybrid search and agentic loops.",
    },
    {
        "question":     "What retrieval methodology does the system use?",
        "ground_truth": "Hybrid FAISS dense search plus BM25 sparse search, merged with Reciprocal Rank Fusion and cross-encoder reranking.",
    },
    {
        "question":     "What embedding model is used for dense retrieval?",
        "ground_truth": "BAAI/bge-m3 with 1024-dimensional embeddings.",
    },
    {
        "question":     "What local LLM does the system use?",
        "ground_truth": "Ollama with the llama3.2 model.",
    },
    {
        "question":     "What recommendations does the report make for deployment?",
        "ground_truth": "Use Ollama for local inference, set faithfulness threshold to 0.70 in CI, use 800-char chunks with 150 overlap, and use Tavily only as last-resort fallback.",
    },
]


def run_evaluation() -> dict:
    logger.info(f"Running RAGAs evaluation on {len(EVAL_DATASET)} questions …")

    questions, answers, contexts, ground_truths = [], [], [], []

    for item in EVAL_DATASET:
        q  = item["question"]
        gt = item["ground_truth"]

        result    = ask(q)
        answer    = result["answer"]
        ctx_texts = [c["text"] for c in result["sources"]]

        questions.append(q)
        answers.append(answer)
        contexts.append(ctx_texts if ctx_texts else ["No context retrieved."])
        ground_truths.append(gt)

    dataset = Dataset.from_dict({
        "question":     questions,
        "answer":       answers,
        "contexts":     contexts,
        "ground_truth": ground_truths,
    })

    result = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )

    scores = {k: round(float(v), 4) for k, v in result.items()}
    SCORES_FILE.write_text(json.dumps(scores, indent=2))
    logger.success(f"Scores saved to {SCORES_FILE}")

    print("\n── RAGAs Evaluation Results ─────────────────────")
    for metric, score in scores.items():
        bar = "█" * int(score * 20)
        print(f"  {metric:<25} {score:.4f}  {bar}")
    print("─────────────────────────────────────────────────\n")

    return scores


if __name__ == "__main__":
    run_evaluation()
