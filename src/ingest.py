"""
ingest.py — PDF Ingestion Pipeline with MLflow Experiment Tracking
==================================================================
This script is the first stage of the DVC pipeline.  It:
  1. Reads every PDF in data/raw/
  2. Splits the text into overlapping chunks (configurable via params.yaml)
  3. Embeds and upserts the chunks into a persistent ChromaDB collection
  4. Logs all hyperparameters and the resulting metric to MLflow

Why MLflow here?
  Chunk size and overlap directly affect retrieval quality.  By logging
  them as MLflow parameters alongside the total_chunks metric, we can
  later correlate ingestion settings with downstream evaluation scores
  and find the Pareto-optimal configuration.
"""

import os
import sys
import glob
import yaml
import mlflow
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def extract_text_from_pdf(pdf_path: str) -> str:
    """Return the full text of a single PDF."""
    reader = PdfReader(pdf_path)
    return "".join(page.extract_text() or "" for page in reader.pages)


def run_ingestion(params: dict) -> int:
    """
    Core ingestion logic.  Returns total number of chunks stored.

    Parameters are read from the 'ingest' and 'mlflow' sections of params.yaml
    so that DVC can detect parameter changes and decide whether to re-run this stage.
    """
    cfg = params["ingest"]
    mlflow_cfg = params["mlflow"]

    # ── 1. Discover PDFs ─────────────────────────────────────────────────
    pdf_pattern = os.path.join(cfg["pdf_dir"], "*.pdf")
    pdf_files = sorted(glob.glob(pdf_pattern))

    if not pdf_files:
        print(f"[ingest] No PDFs found in {cfg['pdf_dir']}. Nothing to do.")
        return 0

    print(f"[ingest] Found {len(pdf_files)} PDF(s) in {cfg['pdf_dir']}")

    # ── 2. Extract & Chunk ───────────────────────────────────────────────
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg["chunk_size"],
        chunk_overlap=cfg["chunk_overlap"],
    )

    all_chunks: list[str] = []
    all_ids: list[str] = []
    all_meta: list[dict] = []

    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        text = extract_text_from_pdf(pdf_path)
        chunks = splitter.split_text(text)
        print(f"  -> {filename}: {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{filename}_{i}")
            all_meta.append({"source": filename})

    total_chunks = len(all_chunks)
    print(f"[ingest] Total chunks across all PDFs: {total_chunks}")

    # ── 3. Embed & Store in ChromaDB ─────────────────────────────────────
    chroma_client = chromadb.PersistentClient(path=cfg["chroma_dir"])
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=cfg["embedding_model"]
    )
    collection = chroma_client.get_or_create_collection(
        name=cfg["collection_name"],
        embedding_function=emb_fn,
    )

    # Upsert in batches of 500 to avoid memory spikes on large corpora
    batch_size = 500
    for start in range(0, total_chunks, batch_size):
        end = min(start + batch_size, total_chunks)
        collection.upsert(
            documents=all_chunks[start:end],
            ids=all_ids[start:end],
            metadatas=all_meta[start:end],
        )

    print(f"[ingest] ChromaDB collection '{cfg['collection_name']}' now has "
          f"{collection.count()} vectors at {cfg['chroma_dir']}")

    # ── 4. Log to MLflow ─────────────────────────────────────────────────
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    with mlflow.start_run(run_name="ingest"):
        mlflow.log_param("chunk_size", cfg["chunk_size"])
        mlflow.log_param("chunk_overlap", cfg["chunk_overlap"])
        mlflow.log_param("embedding_model", cfg["embedding_model"])
        mlflow.log_param("pdf_count", len(pdf_files))
        mlflow.log_metric("total_chunks", total_chunks)

    print("[ingest] Parameters and metrics logged to MLflow.")
    return total_chunks


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    params = load_params()
    total = run_ingestion(params)
    if total == 0:
        print("[ingest] WARNING: Pipeline produced zero chunks.", file=sys.stderr)
        sys.exit(1)
