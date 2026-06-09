"""
ingestion/ingest.py
───────────────────
Loads PDFs and .txt files, chunks them with metadata (page, source),
then builds the hybrid FAISS+BM25 index.

Drop documents in the data/ folder and call:
    python -m ingestion.ingest
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from loguru import logger

from vectorstore.store import build_index


DATA_DIR     = Path("data")
CHUNK_SIZE   = 800
CHUNK_OVERLAP = 150


def _append_chunks(
    chunks: List[str],
    metas: List[Dict[str, Any]],
    text: str,
    source: str,
    page: int,
    splitter: RecursiveCharacterTextSplitter,
) -> None:
    for chunk in splitter.split_text(text):
        if len(chunk.strip()) < 30:
            continue
        chunks.append(chunk)
        metas.append({"source": source, "page": page})


def load_pdfs(data_dir: Path = DATA_DIR) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Loads all PDFs and plain-text files from data/ directory.
    Returns (chunks, metadatas).
    Each metadata dict: {"source": filename, "page": page_number}
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: List[str]            = []
    all_metas:  List[Dict[str, Any]] = []
    pdf_files  = list(data_dir.glob("*.pdf"))
    txt_files  = list(data_dir.glob("*.txt"))

    if not pdf_files and not txt_files:
        logger.warning(f"No documents found in {data_dir}. Add PDFs or .txt files and re-run.")
        return [], []

    for pdf_path in pdf_files:
        logger.info(f"Loading: {pdf_path.name}")
        loader    = PyPDFLoader(str(pdf_path))
        documents = loader.load()

        for doc in documents:
            page_num = doc.metadata.get("page", 0)
            _append_chunks(
                all_chunks, all_metas,
                doc.page_content, pdf_path.name, page_num + 1, splitter,
            )

    for txt_path in txt_files:
        logger.info(f"Loading: {txt_path.name}")
        content = txt_path.read_text(encoding="utf-8")
        _append_chunks(all_chunks, all_metas, content, txt_path.name, 1, splitter)

    file_count = len(pdf_files) + len(txt_files)
    logger.success(f"Loaded {len(all_chunks)} chunks from {file_count} file(s)")
    return all_chunks, all_metas


def run_ingestion() -> None:
    chunks, metas = load_pdfs()
    if chunks:
        build_index(chunks, metas)
        logger.success("Ingestion complete. Index is ready.")


if __name__ == "__main__":
    run_ingestion()
