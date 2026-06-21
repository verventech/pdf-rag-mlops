# Architecture: RAG PDF MLOps System

This document describes the system architecture, data flow, and design decisions.

## Core Components

1. **Data Ingestion** (src/ingest.py): PDFs → Chunks → Embeddings → ChromaDB
2. **Inference API** (src/api.py): Query → Retrieval → LLM Generation → Answer  
3. **Evaluation** (src/evaluate.py): LLM-as-a-Judge quality gate
4. **Kubernetes**: GPU orchestration on K3s
5. **CI/CD**: 7-stage Jenkins pipeline

## Design Decisions

- **DVC**: Track PDFs for reproducibility
- **MLflow**: Correlate hyperparams with eval scores
- **Ollama**: Local LLM (no API costs)
- **ChromaDB**: Open-source vector DB
- **Kubernetes**: GPU scheduling and auto-scaling

See SPRINT-LOG.md for development history and ROADMAP.md for future work.
