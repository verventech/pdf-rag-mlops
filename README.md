# RAG PDF MLOps — Production RAG on Kubernetes with GPU Orchestration

> **From DevOps to MLOps**: This repository evolves a basic "upload PDF → ask questions"
> application into a fully governed ML pipeline with data versioning, experiment tracking,
> automated evaluation, and Kubernetes-native deployment on GPU hardware.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Why MLOps? (The Problem Statement)](#why-mlops-the-problem-statement)
3. [Infrastructure Layout](#infrastructure-layout)
4. [Repository Structure](#repository-structure)
5. [Deep Dive: Each Tool and Why We Use It](#deep-dive-each-tool-and-why-we-use-it)
   - [DVC — Data Version Control](#dvc--data-version-control)
   - [MLflow — Experiment Tracking](#mlflow--experiment-tracking)
   - [Ollama — Local LLM Inference](#ollama--local-llm-inference)
   - [LLM-as-a-Judge — Automated Evaluation](#llm-as-a-judge--automated-evaluation)
6. [The Math Behind RAG](#the-math-behind-rag)
   - [Cosine Similarity](#cosine-similarity)
   - [KS-Test for Embedding Drift](#ks-test-for-embedding-drift)
7. [Pipeline Walkthrough](#pipeline-walkthrough)
8. [Getting Started](#getting-started)
9. [Configuration Reference (params.yaml)](#configuration-reference-paramsyaml)
10. [Kubernetes Deployment](#kubernetes-deployment)
11. [CI/CD with Jenkins](#cicd-with-jenkins)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Jenkins CI/CD                                │
│  ┌──────────┐  ┌──────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │ DVC Pull │→ │ Ingest   │→ │ Evaluate     │→ │ Build & Deploy│  │
│  │          │  │ (MLflow) │  │ (Judge Gate) │  │ (K8s)        │  │
│  └──────────┘  └──────────┘  └──────────────┘  └───────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
            ┌──────────┐   ┌──────────────┐  ┌──────────┐
            │ ChromaDB │   │  MLflow UI   │  │ Ollama   │
            │ (Vectors)│   │  (Tracking)  │  │ (Llama-3)│
            └──────────┘   └──────────────┘  └──────────┘
                    │                               │
                    └───────────┬───────────────────┘
                                ▼
                        ┌──────────────┐
                        │  FastAPI     │
                        │  RAG API     │
                        │  (src/api.py)│
                        └──────────────┘
```

---

## Why MLOps? (The Problem Statement)

A basic RAG application has a hidden problem: **it looks like software, but it behaves
like a model.** Here is why standard DevOps is not enough:

| Problem | DevOps Answer | MLOps Answer |
|---------|--------------|--------------|
| "Which PDF version produced this answer?" | Git commit hash | **DVC** tracks data + code together |
| "Why did answer quality drop last week?" | Check logs | **MLflow** correlates params → metrics over time |
| "Is the new chunking strategy better?" | Manual testing | **LLM-as-a-Judge** gives a quantitative score |
| "Can we block a bad model from deploying?" | Unit tests | **Quality gate** in CI — `sys.exit(1)` if score < threshold |

The core insight is: **your data is a first-class artifact, just like your code.**
When you change a PDF corpus, you need the same rigor (versioning, testing, rollback)
that Git gives you for source code.

---

## Infrastructure Layout

```
┌──────────────────────────┐     ┌──────────────────────────────────┐
│   Master Node            │     │   Worker Node (GPU)              │
│   Intel NUC (K3s)        │     │   Ubuntu + RTX 3090 (24GB VRAM) │
│                          │     │                                  │
│  • K3s control plane     │────▶│  • Ollama (Llama-3)              │
│  • MLflow server         │     │  • RAG API pod (GPU scheduled)   │
│  • Jenkins               │     │  • ChromaDB (PVC)                │
│  • Traefik ingress       │     │  • SentenceTransformers (GPU)    │
└──────────────────────────┘     └──────────────────────────────────┘
```

The `nodeSelector: nvidia.com/gpu: "true"` in our K8s manifest ensures the RAG API
pod lands on the GPU worker.  The `resources.limits.nvidia.com/gpu: 1` tells the
NVIDIA device plugin to allocate exactly one GPU to the container.

---

## Repository Structure

```
.
├── params.yaml                 # Single source of truth for all configs
├── dvc.yaml                    # DVC pipeline definition (ingest → evaluate)
├── Jenkinsfile                 # CI/CD pipeline (pull → ingest → evaluate → deploy)
├── Dockerfile                  # Container image for the RAG API
├── requirements.txt            # Python dependencies
├── .dvc/                       # DVC internal config
├── .dvcignore                  # Files DVC should skip
├── .gitignore                  # Files Git should skip
│
├── src/
│   ├── ingest.py               # PDF → chunks → ChromaDB + MLflow logging
│   ├── api.py                  # FastAPI server (Ollama + ChromaDB)
│   └── evaluate.py             # LLM-as-a-Judge quality gate
│
├── data/
│   ├── raw/                    # Raw PDFs (DVC-tracked)
│   ├── processed/
│   │   └── chromadb/           # ChromaDB vector store (DVC-tracked)
│   └── eval/
│       └── gold_set.json       # Ground-truth Q&A pairs
│
├── k8s/
│   └── deployment.yaml         # K8s manifests (ConfigMap, PVC, Deployment, Service, Ingress)
│
├── backend-api/                # (Legacy) Original Groq-based backend
├── frontend-ui/                # (Legacy) Original Streamlit frontend
└── README.md                   # You are here
```

---

## Deep Dive: Each Tool and Why We Use It

### DVC — Data Version Control

**What it does**: DVC extends Git to track large files (PDFs, vector databases) without
storing them in the Git repository itself.  Instead, Git stores a lightweight `.dvc`
pointer file while the actual data lives in a remote storage backend (S3, GCS, NAS, etc.).

**Why we need it**: Imagine you re-index your PDFs with a new chunking strategy.  If
quality drops, you need to roll back not just the code but also the vector store.
DVC makes this a single command: `dvc checkout <old-commit>`.

**How it works in this repo**:

```
data/raw/          → DVC-tracked (raw PDF corpus)
data/processed/    → DVC-tracked (ChromaDB output of the ingest stage)
```

The `dvc.yaml` pipeline file defines two stages:

```yaml
stages:
  ingest:     # Runs when PDFs or chunking params change
  evaluate:   # Runs when the vector store or eval config changes
```

Run `dvc repro` to execute the full pipeline.  DVC computes MD5 hashes of all
dependencies and only re-runs stages whose inputs have changed.

### MLflow — Experiment Tracking

**What it does**: MLflow logs parameters, metrics, and artifacts for every pipeline run,
creating a searchable history of experiments.

**Why we need it**: Tuning a RAG system means adjusting `chunk_size`, `chunk_overlap`,
`embedding_model`, and `top_k`.  Without tracking, you are flying blind — you cannot
answer "which configuration produced the best retrieval quality?"

**What we log**:

| Stage     | Parameters                                | Metrics          |
|-----------|-------------------------------------------|------------------|
| `ingest`  | `chunk_size`, `chunk_overlap`, `embedding_model` | `total_chunks` |
| `evaluate`| `judge_model`, `gold_set_size`, `score_threshold` | `avg_judge_score`, per-question scores |

MLflow runs on the K3s cluster (see `k8s/deployment.yaml`) and is accessible via
the ingress at `/mlflow`.

### Ollama — Local LLM Inference

**What it does**: Ollama wraps open-source LLMs (Llama-3, Mistral, etc.) behind a
simple REST API.  It handles model downloading, quantization, and GPU memory management.

**Why we use it instead of Groq/OpenAI**:

1. **Data privacy**: PDFs never leave your network.
2. **Cost**: Zero per-token cost after hardware investment.
3. **Latency**: Local GPU inference avoids internet round-trips.
4. **Availability**: No API rate limits or outages.

The RTX 3090 has 24GB VRAM, which comfortably runs Llama-3 8B at 4-bit quantization
(~5GB) with headroom for SentenceTransformers embeddings (~400MB).

### LLM-as-a-Judge — Automated Evaluation

**What it does**: Instead of relying on surface-level metrics (BLEU, ROUGE), we use
a second LLM call to *semantically evaluate* the RAG system's answer against ground truth.

**Why it matters**: Consider this example:

- **Ground truth**: "The campus is in Srinagar, J&K."
- **RAG answer**: "Verventech's Srinagar campus is located in Jammu & Kashmir, India."
- **BLEU score**: ~0.3 (low, because the wording differs)
- **LLM Judge score**: ~0.95 (high, because the meaning is identical)

Traditional n-gram metrics penalize correct paraphrases.  An LLM judge understands
that "J&K" and "Jammu & Kashmir, India" are the same entity.

**The quality gate**: If the average judge score across all gold-set questions falls
below `evaluate.score_threshold` (default: 0.7), `evaluate.py` calls `sys.exit(1)`,
which fails the Jenkins build and **blocks deployment**.  This prevents regressions
from reaching production.

---

## The Math Behind RAG

### Cosine Similarity

When you ask a question, ChromaDB must find the most relevant text chunks.  It does
this by computing the **cosine similarity** between the question's embedding vector
and every stored chunk embedding.

Given two vectors **a** and **b** in ℝⁿ:

```
                    a · b           Σᵢ aᵢbᵢ
cos(θ) = ──────────────────── = ─────────────────────
          ‖a‖ × ‖b‖          √(Σᵢ aᵢ²) × √(Σᵢ bᵢ²)
```

**Intuition**: Cosine similarity measures the *angle* between two vectors, ignoring
their magnitude.  Two documents about the same topic will point in similar directions
in embedding space, even if one is longer than the other.

| cos(θ) | Meaning |
|--------|---------|
| 1.0 | Identical direction (semantically identical) |
| 0.0 | Orthogonal (unrelated topics) |
| -1.0 | Opposite direction (rare with modern embeddings) |

**Why not Euclidean distance?** Euclidean distance is affected by vector magnitude.
A long document and a short document about the same topic would have different magnitudes
but similar directions.  Cosine similarity normalizes this away.

**Example with `all-MiniLM-L6-v2`**: This model produces 384-dimensional vectors.
When you query "Where is the Srinagar campus?", the model maps it to a point in
384-dimensional space.  ChromaDB then finds the `top_k` chunks whose 384-d vectors
have the highest cosine similarity to the query vector.

### KS-Test for Embedding Drift

**The Problem**: Over time, the distribution of your embeddings can shift.  This
happens when:
- New PDFs cover different topics than the training corpus
- You swap the embedding model
- The underlying text preprocessing changes

**What is the Kolmogorov-Smirnov Test?**

The KS-test is a non-parametric statistical test that compares two probability
distributions.  It answers: "Are these two samples drawn from the same distribution?"

Given two empirical cumulative distribution functions (ECDFs) Fₙ(x) and Gₘ(x):

```
D = sup |Fₙ(x) - Gₘ(x)|
     x
```

Where `sup` is the supremum (maximum) over all x.  The KS statistic **D** is the
largest vertical distance between the two ECDFs.

**How to apply it to RAG**:

1. **Baseline**: After initial ingestion, compute pairwise cosine similarities of a
   random sample of embeddings.  Store this distribution.
2. **Monitor**: After each new ingestion, compute the same similarity distribution.
3. **Test**: Run a two-sample KS-test between the baseline and current distributions.
4. **Alert**: If the p-value < 0.05, the distributions are statistically different,
   indicating **embedding drift**.

```python
from scipy.stats import ks_2samp
import numpy as np

# baseline_sims: cosine similarities from the initial corpus
# current_sims:  cosine similarities from the latest ingestion
statistic, p_value = ks_2samp(baseline_sims, current_sims)

if p_value < 0.05:
    print(f"DRIFT DETECTED: KS={statistic:.4f}, p={p_value:.6f}")
```

**Why KS and not a t-test?** The t-test assumes normally distributed data.  Cosine
similarity distributions are often skewed or multimodal (clusters of related topics),
violating the normality assumption.  The KS-test makes no distributional assumptions —
it works on any shape of data.

**Why this matters for MLOps**: Embedding drift is the RAG equivalent of data drift
in traditional ML.  If your embeddings shift, retrieval quality degrades silently.
The KS-test gives you an automated, quantitative signal to trigger re-evaluation
or re-indexing.

---

## Pipeline Walkthrough

### Stage 1: Ingest (`src/ingest.py`)

```
PDFs in data/raw/
    │
    ▼
PyPDF: Extract raw text
    │
    ▼
LangChain RecursiveCharacterTextSplitter
  (chunk_size=500, overlap=50)
    │
    ▼
SentenceTransformers: Embed each chunk → 384-d vector
    │
    ▼
ChromaDB: Upsert vectors + metadata → data/processed/chromadb/
    │
    ▼
MLflow: Log params (chunk_size, overlap, model) + metric (total_chunks)
```

### Stage 2: Evaluate (`src/evaluate.py`)

```
gold_set.json (question + ground_truth pairs)
    │
    ▼
For each pair:
  ├─ Query RAG API → get predicted answer
  ├─ Send to Judge LLM (Llama-3 via Ollama)
  │   "Score this answer 0.0–1.0"
  └─ Collect score
    │
    ▼
Compute average score
    │
    ▼
avg >= threshold? ──YES──▶ Pipeline continues (deploy)
    │
    NO
    │
    ▼
sys.exit(1) ──▶ Jenkins build FAILS (deployment blocked)
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- Ollama installed with Llama-3 pulled (`ollama pull llama3`)
- A K3s cluster with an NVIDIA GPU worker node
- Jenkins with Docker and kubectl access

### Local Development

```bash
# 1. Clone and enter the repo
git clone <repo-url> && cd rag-pdf-mlops

# 2. Create a virtual environment
python -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Initialize DVC (if not already done)
dvc init

# 5. Place your PDFs in data/raw/
cp /path/to/your/documents/*.pdf data/raw/

# 6. Run the ingestion pipeline
#    (Set MLflow tracking URI to a local server or use 'file:./mlruns')
export MLFLOW_TRACKING_URI=http://localhost:5000
python src/ingest.py

# 7. Start the API server
#    (Ensure Ollama is running: ollama serve)
export OLLAMA_HOST=http://localhost:11434
python src/api.py

# 8. In another terminal, run evaluation
export RAG_API_URL=http://localhost:8000
export OLLAMA_HOST=http://localhost:11434
python src/evaluate.py

# 9. Run the full DVC pipeline
dvc repro
```

### Running MLflow Locally

```bash
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

Then visit `http://localhost:5000` to see your experiment runs.

---

## Configuration Reference (params.yaml)

All tunables are centralized in `params.yaml`.  Both DVC and the Python scripts
read from this file, ensuring a single source of truth.

| Section | Key | Default | Description |
|---------|-----|---------|-------------|
| `ingest` | `pdf_dir` | `data/raw` | Directory containing source PDFs |
| `ingest` | `chroma_dir` | `data/processed/chromadb` | ChromaDB storage path |
| `ingest` | `collection_name` | `pdf_knowledge` | ChromaDB collection name |
| `ingest` | `chunk_size` | `500` | Characters per text chunk |
| `ingest` | `chunk_overlap` | `50` | Overlap between chunks |
| `ingest` | `embedding_model` | `all-MiniLM-L6-v2` | SentenceTransformers model |
| `api` | `ollama_base_url` | `http://ollama-service:11434` | Ollama endpoint |
| `api` | `llm_model` | `llama3` | Model tag for generation |
| `api` | `temperature` | `0.1` | Generation temperature |
| `api` | `top_k_results` | `3` | Chunks to retrieve |
| `api` | `port` | `8000` | API listen port |
| `evaluate` | `gold_set_path` | `data/eval/gold_set.json` | Ground-truth path |
| `evaluate` | `score_threshold` | `0.7` | Minimum avg score to pass |
| `evaluate` | `judge_model` | `llama3` | Model for the judge |
| `evaluate` | `judge_temperature` | `0.0` | Deterministic judging |
| `mlflow` | `tracking_uri` | `http://mlflow-service:5000` | MLflow server URL |
| `mlflow` | `experiment_name` | `rag-pdf-pipeline` | Experiment name |

---

## Kubernetes Deployment

### Manifests (`k8s/deployment.yaml`)

The manifest file contains:

| Resource | Name | Purpose |
|----------|------|---------|
| ConfigMap | `rag-mlops-config` | Stores `OLLAMA_HOST` |
| PVC | `rag-chromadb-pvc` | 5Gi for ChromaDB persistence |
| Deployment | `rag-api` | FastAPI + GPU (`nvidia.com/gpu: 1`) |
| Service | `rag-api-service` | ClusterIP on port 8000 |
| Deployment | `mlflow-server` | MLflow tracking server |
| PVC | `mlflow-pvc` | 5Gi for MLflow data |
| Service | `mlflow-service` | ClusterIP on port 5000 |
| Ingress | `rag-mlops-ingress` | Traefik routes for API + MLflow |

### GPU Scheduling

The RAG API deployment uses two mechanisms to land on the GPU node:

```yaml
nodeSelector:
  nvidia.com/gpu: "true"      # Only nodes labeled with this key
resources:
  limits:
    nvidia.com/gpu: 1          # Request exactly one GPU device
```

The NVIDIA GPU Operator (or device plugin) on the worker node advertises
`nvidia.com/gpu` as a schedulable resource.  When the pod requests it,
the Kubernetes scheduler places it on the only node that has a GPU.

### Health Checks

```yaml
readinessProbe:
  httpGet:
    path: /health
    port: 8000
  initialDelaySeconds: 15     # Wait for model loading
livenessProbe:
  httpGet:
    path: /health
    port: 8000
  initialDelaySeconds: 30     # Generous timeout for cold starts
```

---

## CI/CD with Jenkins

The `Jenkinsfile` implements a seven-stage pipeline:

```
DVC Pull → Ingest → Evaluate → Build & Push → Deploy Staging → Approval → Deploy Prod
```

**Key design decisions**:

1. **Evaluate as a gate**: If `evaluate.py` exits with code 1, Jenkins marks the build
   as FAILED and skips all deployment stages.  This prevents quality regressions from
   reaching any environment.

2. **`envsubst` templating**: The K8s manifests use `${VARIABLE}` placeholders.
   Jenkins exports the appropriate values and pipes the file through `envsubst` before
   applying.  This avoids maintaining separate YAML files per environment.

3. **Manual approval**: The staging → production promotion requires human sign-off,
   providing a final safety net before production changes.

---

## License

This project is for educational purposes as part of the Verventech DevOps/MLOps curriculum.
