# EvidenceFlow - Enterprise Multi-Agent Document Intelligence Platform

EvidenceFlow is a local-first, citation-grounded document intelligence platform built with FastAPI, LangChain, LangGraph, Qdrant, and Ollama. It combines hybrid retrieval, reranking, claim-level grounding, and a Next.js dashboard without requiring paid OpenAI or Claude services.

> **Latest update (2026-12-22):** This version improves stable citation references, hybrid retrieval and answer validation; preserves the LangGraph critique and insufficient-evidence paths; and adds focused regression coverage. See **Latest Engineering Improvements** below.

## What This Builds

- Document ingestion for PDFs, Markdown, text, CSV, JSON and web-ready sources.
- Semantic chunking with metadata preservation.
- Embeddings stored in Qdrant for semantic retrieval.
- LangGraph multi-agent workflow with retrieval, answer synthesis, a self-checking critic, feedback-loop retry and an explicit "insufficient evidence" exit.
- Hybrid retrieval (BM25 + dense) fused with Reciprocal Rank Fusion.
- Two-stage retrieval with a neural cross-encoder reranker as the second stage.
- Source confidence scoring (freshness + glob-keyed trust weights + dense/BM25 agreement) multiplied into the reranker score so trusted sources rise in ranking.
- Content-hash deduplication at ingest, so the same chunk appearing in multiple files isn't indexed or BM25-corpused twice.
- Per-claim citation grounding: every sentence in an answer is verified against the chunks it cites and the run is rejected when too many sentences are unsupported.
- Intent-aware answer validation for project stack, retrieval methods, architecture, programming languages, and machine-learning model questions.
- Stable document and chunk references that survive retrieval, reranking, graph transitions, and citation rendering.
- SQLite-backed caching for embeddings, cross-encoder scoring and final answers; JSON-structured logging with per-query trace IDs and a `/metrics` endpoint.
- CI eval gate covering a happy-path dataset and an adversarial dataset, with a fixture-replay mode so real engine behavior can be checked offline.
- Model routing and token budgeting across local models served by Ollama.
- FastAPI service for ingestion, querying, health checks and evaluation hooks.
- Docker Compose for local infrastructure and CI-ready Docker build.
- Optional LangSmith tracing for latency, token and workflow inspection.

## Latest Engineering Improvements

- **Citation grounding:** Claims retain explicit citation markers and are checked against the cited retrieved chunks. The response includes claim-level support details and source/page information for the UI.
- **Stable chunk references:** Ingestion assigns stable document IDs, content hashes, and chunk references. These identifiers and source metadata are preserved through Qdrant storage, retrieval, reranking, and API responses.
- **Hybrid retrieval:** Dense vector and BM25 keyword results are fused with Reciprocal Rank Fusion and can be reranked by a cross-encoder. BM25 indexing retains existing corpus entries across incremental ingests, and fusion prefers stable chunk identity.
- **LangGraph workflow fixes:** State updates preserve answer-validation and citation data. The critique stage remains in the workflow; invalid extracted answers route to the existing fallback instead of passing based on lexical overlap alone.
- **Answer validation:** Recognized project questions use evidence-derived extraction and validate requested items, missing or extra items, evidence support, and distinctions between retrieval methods and later processing stages. Irrelevant documents are not used when a matching project passage is available.
- **Regression tests:** Focused coverage exercises ingestion metadata, Qdrant metadata round-trips, BM25/hybrid retrieval, reranking, citation association, claim grounding, streaming responses, answer validation, and insufficient-evidence routing.

The answer-validation result is exposed as `answer_validation` in query responses. Lexical grounding remains a support signal; it is not a substitute for validating the answer against the requested evidence and item set.

## Architecture

```text
Documents
  -> format loaders and metadata normalization
  -> semantic chunking, stable IDs, and deduplication
  -> embeddings -> Qdrant
  -> BM25 corpus

Question
  -> dense + BM25 retrieval
  -> Reciprocal Rank Fusion
  -> optional cross-encoder reranking
  -> intent and source-specific evidence selection
  -> LangGraph answer/extraction
  -> citations + claim grounding + answer validation
  -> critique
       -> finalize when supported
       -> rewrite/retrieve within the retry limit
       -> insufficient-evidence fallback when unsupported
  -> FastAPI response / Next.js dashboard
```

The ingestion API and query workflow are served by FastAPI. Qdrant stores vectors, Ollama serves local chat models, SQLite backs local caches, and the Next.js dashboard presents answers, citations, grounding, metrics, and ingestion/evaluation views.

## Stack

- Python 3.11+
- FastAPI and Pydantic
- LangChain and LangGraph
- Qdrant vector database
- Sentence Transformers embeddings, BM25 (`rank-bm25`), and cross-encoder reranking
- Ollama local LLM runtime
- SQLite caching
- Next.js 15, React 19, and TypeScript dashboard
- Docker and Docker Compose
- Pytest

## Project Layout

```text
.
├── src/rag_engine
│   ├── api              # FastAPI entrypoints
│   ├── agents           # LangGraph state and workflow
│   ├── chunking         # Semantic chunking
│   ├── config           # Runtime settings
│   ├── embeddings       # Embedding provider factory
│   ├── evaluation       # Grounding and hallucination checks
│   ├── ingestion        # Loaders and ingestion pipeline
│   ├── observability    # Tracing and metrics helpers
│   ├── retrieval        # Retriever assembly
│   ├── routing          # Model routing and token budgeting
│   ├── tools            # Structured data tools
│   └── vectorstore      # Qdrant integration
├── data
│   ├── raw              # Source documents
│   └── processed        # Generated artifacts
├── docs                 # Architecture notes
├── scripts              # Operational scripts
├── web                  # Next.js dashboard for queries, citations, grounding, and metrics
└── tests
```

## Quick Start

### Option A: Docker Compose (recommended; commands below use PowerShell)

1. Create an environment file:

```powershell
Copy-Item .env.example .env
```

2. Start the full stack (API, Qdrant, Ollama):

```powershell
docker compose up -d
```

The API container builds on first use if its image is not present. The Qdrant collection is created on first ingest, and the Ollama connection is established lazily on the first query.

3. Configure `CHAT_MODEL_FAST`, `CHAT_MODEL_REASONING`, and `CHAT_MODEL_STRUCTURED` in `.env` for models that fit your machine, then pull the model(s) you intend to use:

```powershell
docker compose exec ollama ollama pull mistral:7b
```

This pulls the sample `CHAT_MODEL_FAST`. Replace the model name with the model configured in your `.env`. The example `.env` also lists 7B/8B models; those may not fit machines with limited RAM. Select models for your available memory rather than pulling every configured model. Ollama model weights are stored in a Docker volume, not in the repository.

4. Copy documents you are authorized to process into `data\raw\`. This folder is bind-mounted to the API container and ignored by Git. Trigger ingestion:

```powershell
Invoke-RestMethod -Uri http://localhost:8000/ingest `
  -Method Post `
  -ContentType 'application/json' `
  -Body '{"source_path":"data/raw"}'
```

5. Ask a question:

```powershell
Invoke-RestMethod -Uri http://localhost:8000/query `
  -Method Post `
  -ContentType 'application/json' `
  -Body '{"question":"What are the main themes in the ingested documents?"}'
```

The response includes the answer, citations, `answer_validation` when applicable, `claim_grounding`, `grounded_claim_rate`, `pipeline_trace`, and `status`. The status is `"insufficient_evidence"` when the workflow cannot support an answer; unsupported information is not filled in with fabricated citations.

6. Start the optional dashboard:

```powershell
Set-Location web
Copy-Item .env.local.example .env.local
npm ci
npm run dev
```

Open `http://localhost:3000`. The dashboard proxies `/api/query` and
`/api/metrics` to FastAPI through `RAG_API_URL`, then shows the answer,
citations, per-claim grounding, pipeline trace and runtime counters.

7. Evaluate the engine against a JSONL of cases:

```powershell
rag-eval --cases data/eval/seed_cases.jsonl --format markdown
```

Customize `data/eval/seed_cases.jsonl` for your own corpus before running.
The companion `data/eval/adversarial_cases.jsonl` is meant to *fail* —
each case is a question the engine should refuse with
`status: "insufficient_evidence"`. To run the harness offline against
captured outputs, pass `--fixture data/eval/fixtures/seed.json`. Refresh
fixtures from a live stack with `python scripts/eval_capture.py`.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the case schema and
the feedback-loop semantics.

### Option B: Local Python (no API container)

1. Start infrastructure only:

```powershell
docker compose up -d qdrant ollama
```

2. Create and activate a Python 3.11+ environment, install the project, and run the API:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
rag-ingest --source data/raw
uvicorn rag_engine.api.main:app --reload
```

Run the focused and full test suites with:

```powershell
python -m pytest
```

## Deployment Notes

This repo includes `vercel.json` for a lightweight FastAPI deployment shape. For heavier RAG workloads, deploy the API as a container service and keep Qdrant as a managed or long-running service. Vercel is best used for thin API routes or a frontend gateway.

## Environment

The default setup uses local providers:

- `OLLAMA_BASE_URL=http://localhost:11434`
- `CHAT_MODEL_FAST=mistral:7b`
- `CHAT_MODEL_REASONING=llama3.1:8b`
- `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`
- `QDRANT_URL=http://localhost:6333`
- `ENABLE_FEEDBACK_LOOP=true` (set to `false` to keep the legacy linear pipeline)
- `GROUNDING_THRESHOLD=0.6` (minimum score to skip the rewrite-and-retry loop)
- `MAX_RETRY_ITERATIONS=1` (hard cap on feedback-loop iterations per query)
- `ENFORCE_PER_CLAIM_CITATIONS=true` (set to `false` to keep claim grounding for visibility only and skip the gate)
- `CLAIM_SUPPORT_THRESHOLD=0.2` (term-overlap floor for a single claim to count as supported)
- `MIN_GROUNDED_CLAIM_RATE=0.5` (fraction of claims that must be grounded for the answer to ship)
- `RETRIEVAL_MODE=hybrid` (`dense` to disable BM25 fusion)
- `BM25_INDEX_PATH=data/processed/bm25_index.pkl` (rebuilt on every ingest)
- `RRF_K=60` (Reciprocal Rank Fusion constant)
- `RETRIEVE_K=20` (first-stage candidate pool, narrowed to `TOP_K` by the reranker)
- `RERANKER_MODE=cross_encoder` (`keyword` for the term-overlap heuristic, `disabled` to skip reranking entirely)
- `CROSS_ENCODER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2` (~80 MB, downloaded on first use)
- `ENABLE_INGEST_DEDUP=true` (set to `false` to keep duplicate chunks; the SHA-256 hash is still written to metadata so you can dedupe later)
- `ENABLE_SOURCE_CONFIDENCE=true` (multiplies reranker scores by freshness × trust × agreement)
- `FRESHNESS_HALF_LIFE_DAYS=365` (how fast a doc's freshness signal decays)
- `AGREEMENT_BOOST=1.2` (multiplier when both dense and BM25 ranked a doc)
- `SOURCE_WEIGHTS={}` (JSON dict mapping glob -> trust multiplier; e.g. `{"docs/**": 1.2}`)
- `EVAL_BASELINE_GROUNDING=0.0` (CI eval gate floor for `seed.mean_grounding`; raise to gate on regressions)
- `EVAL_BASELINE_STATUS_MATCH_RATE=0.0` (CI eval gate floor for `status_match_rate` on both datasets; catches adversarial cases that stop being refused)
- `CACHE_ENABLED=true` (set to `false` to bypass all caches)
- `CACHE_PATH=data/processed/cache.sqlite` (single SQLite file holding embedding, reranker and answer namespaces)
- `CACHE_TTL_SECONDS=86400` (default expiry; embeddings can be much longer in practice, answer cache benefits from shorter)
- `ANSWER_CACHE_ENABLED=true` (orthogonal toggle for the question-keyed answer cache; pass `bypass_cache=true` on a `/query` to fetch fresh)
- `LOG_FORMAT=json` (set to `text` for human-readable lines instead)

LangSmith is optional. Enable it only if you want hosted tracing.
