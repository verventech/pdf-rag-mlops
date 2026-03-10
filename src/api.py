"""
api.py — FastAPI Inference Service backed by Ollama (Local Llama-3)
===================================================================
This replaces the original Groq-based API with a fully local inference
path.  The RTX 3090 worker node runs Ollama as a K8s service; this API
queries it over HTTP via the `ollama` Python library.

Architecture:
  Browser/Client  ──▶  FastAPI (this service)  ──▶  ChromaDB (retrieval)
                                                 ──▶  Ollama/Llama-3 (generation)

All tunables (model name, temperature, top_k) are read from params.yaml
so they stay in sync with the DVC pipeline.
"""

import os
import yaml
import chromadb
from chromadb.utils import embedding_functions
from fastapi import FastAPI, Query, UploadFile, File, HTTPException
from pydantic import BaseModel
import ollama
import shutil
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


params = load_params()
cfg_ingest = params["ingest"]
cfg_api = params["api"]

# ── Vector Store ─────────────────────────────────────────────────────────────
chroma_client = chromadb.PersistentClient(path=cfg_ingest["chroma_dir"])
emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=cfg_ingest["embedding_model"]
)
collection = chroma_client.get_or_create_collection(
    name=cfg_ingest["collection_name"],
    embedding_function=emb_fn,
)

# ── Ollama Client ────────────────────────────────────────────────────────────
# The ollama library uses OLLAMA_HOST env var or defaults to localhost:11434.
# In K8s, set OLLAMA_HOST to the cluster-internal service URL.
ollama_host = os.getenv("OLLAMA_HOST", cfg_api["ollama_base_url"])
ollama_client = ollama.Client(host=ollama_host)

# ── Text Splitter (reused for live uploads) ──────────────────────────────────
splitter = RecursiveCharacterTextSplitter(
    chunk_size=cfg_ingest["chunk_size"],
    chunk_overlap=cfg_ingest["chunk_overlap"],
)

# ── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG PDF MLOps API",
    description="Retrieval-Augmented Generation backed by local Llama-3 via Ollama",
    version="2.0.0",
)


class ChatResponse(BaseModel):
    answer: str
    context: list[str]


class IngestResponse(BaseModel):
    status: str
    chunks: int


@app.get("/health")
async def health():
    """Liveness probe for Kubernetes."""
    return {"status": "healthy"}


@app.post("/upload-pdf/", response_model=IngestResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF at runtime, chunk it, and upsert into ChromaDB.
    This mirrors the batch ingest but works for single ad-hoc documents.
    """
    temp_path = f"/tmp/{file.filename}"
    try:
        with open(temp_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)

        reader = PdfReader(temp_path)
        text = "".join(page.extract_text() or "" for page in reader.pages)
        chunks = splitter.split_text(text)

        if not chunks:
            raise HTTPException(status_code=400, detail="PDF produced zero text chunks.")

        collection.upsert(
            documents=chunks,
            ids=[f"{file.filename}_{i}" for i in range(len(chunks))],
            metadatas=[{"source": file.filename}] * len(chunks),
        )
        return IngestResponse(status="success", chunks=len(chunks))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.get("/chat/", response_model=ChatResponse)
async def chat(question: str = Query(..., min_length=1)):
    """
    Retrieve relevant chunks from ChromaDB, then generate an answer
    using the local Llama-3 model via Ollama.
    """
    results = collection.query(
        query_texts=[question],
        n_results=cfg_api["top_k_results"],
    )

    documents = results["documents"][0] if results["documents"] else []
    context = "\n---\n".join(documents)

    response = ollama_client.chat(
        model=cfg_api["llm_model"],
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Answer the user's question "
                    "using ONLY the provided context. If the context does not "
                    "contain enough information, say so honestly."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
        options={"temperature": cfg_api["temperature"]},
    )

    answer = response["message"]["content"]
    return ChatResponse(answer=answer, context=documents)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api:app",
        host=cfg_api["host"],
        port=cfg_api["port"],
        reload=False,
    )
