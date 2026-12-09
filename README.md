# LLM Fine-Tuning & RAG-Based Domain-Specific Chatbot

A scientific PDF question-answering system combining hybrid retrieval, cross-encoder reranking, Gemma 2 2B Instruct and advisory natural language inference (NLI). Includes a trained-adapter workflow and a FastAPI REST interface.

## Full-stack application

The local research workspace provides JWT authentication, Argon2 password hashing, PostgreSQL persistence, private PDF management, conversation history and hybrid document retrieval. The React/TypeScript/Vite frontend is served by Nginx, which proxies requests to FastAPI.

![Actual Docker retrieval screenshot](docs/evidence/docker-rag-retrieval.png)

The screenshot shows real retrieval from a synthetic battery research PDF, not a generated answer. The relevant passage ranked first (6.68), ahead of unrelated aerodynamics evidence (-11.43). These are reranker scores, not accuracy percentages.

### Architecture

```mermaid
flowchart TD
    U[Browser] --> R[React workspace]
    R --> N[Nginx]
    N --> F[FastAPI]
    F --> A[JWT authentication]
    A --> D[PostgreSQL]
    A --> P[Private PDF storage]
    P --> C[Extraction and chunking]
    C --> V[MiniLM and FAISS]
    C --> B[BM25]
    V --> H[Reciprocal rank fusion]
    B --> H
    H --> X[Cross-encoder reranking]
    X --> S[Ranked evidence and page references]
    S --> R
    F -. Unconfigured provider interface .-> G[Generation API]
    subgraph Separate_GPU_Experiment
        M[Gemma 2 base model] --> L[QLoRA adapter]
    end
```

### Validation

| Check | Result |
|---|---|
| Full-stack regression tests | 14 passed, 3 warnings |
| Earlier GPU experiment regression tests | 30 passed separately |
| Frontend lint | 0 warnings, 0 errors |
| Frontend production build | Passed |
| Linux backend imports and startup | Passed |
| PostgreSQL and Alembic | Connected; 0002_documents head |
| Nginx and frontend HTTP | Passed; HTTP 200 |
| Docker evidence retrieval | Passed |

### Local deployment

See the [Docker deployment guide](docs/docker-deployment.md). The validated application runs at http://localhost:8080 with CPU retrieval and an existing PostgreSQL container on an external Docker network.

- `frontend/`: React research workspace.
- `src/fullstack/`: authentication, database, documents, conversations, retrieval and inference interfaces.
- `migrations_fullstack/`: Alembic migrations.
- `tests/fullstack/`: full-stack tests.
- `compose.yaml` and `deploy/`: container configuration.

Live Gemma generation is not connected to the Docker application. Generation API tests use an injected test provider; real base and QLoRA inference were validated separately in GPU notebooks. The lightweight frontend image uses locally compiled assets; the original multi-stage build remains unverified. Public hosting, fresh-machine installation, production concurrency and comprehensive security auditing remain unvalidated.


## Highlights

- PDF ingestion, 512-character chunks with 64-character overlap and page metadata.
- MiniLM embeddings, FAISS dense retrieval, BM25 lexical retrieval and reciprocal rank fusion.
- Cross-encoder reranking and a bounded 896-token prompt.
- 4-bit NF4 Gemma inference with optional QLoRA adapter.
- Dynamic PDF uploads, source passages and advisory evidence status.
- 30 regression tests passed in the validated Kaggle environment.

## Architecture

```mermaid
flowchart TD
  PDF[PDF documents] --> C[PyMuPDF and chunking]
  C --> F[FAISS index]
  C --> B[BM25 index]
  Q[Question] --> F
  Q --> B
  F --> R[Reciprocal rank fusion]
  B --> R
  R --> X[Cross-encoder reranking]
  X --> P[Bounded context prompt]
  P --> G[Gemma 2 base or QLoRA mode]
  G --> N[Advisory NLI assessment]
  N --> A[Answer and source passages]
```

## Measured results

QLoRA training completed on 2,000 QASPER examples using a Tesla T4. Evaluation used 200 held-out questions.

| Evaluation | Base F1 | Fine-tuned F1 | Base exact match | Fine-tuned exact match |
|---|---:|---:|---:|---:|
| Supplied evidence | 35.79% | 57.54% | 3% | 33.5% |
| Retrieved evidence | 47.90% | 42.90% | 18.5% | 24.5% |

Fine-tuning improved supplied-evidence token F1 by 60.76% relative. It did not improve end-to-end RAG token F1; base mode is therefore the default.

The paper-scoped retrieval benchmark covered 159 papers and 11,273 chunks: Recall@10 75.51%, Hit@10 84.49%, mean base RAG latency 1.82 s.

See [experiment report](docs/scientific-rag-experiment.md) and [integration results](results/).

## Visual experiment evidence

These charts visualize recorded results, not simulated terminal screenshots.

![QA benchmark](docs/evidence/qa-performance.svg)

![Retrieval benchmark](docs/evidence/retrieval.svg)

![FastAPI latency](docs/evidence/api-latency.svg)

![Regression tests](docs/evidence/regression-tests.svg)

Sources: [experiment report](docs/scientific-rag-experiment.md), [API validation JSON](results/api_validation_results.json), [pytest output](results/final_regression_tests.txt), and [successful release CI run](https://github.com/rajadyavath/domain-specific-rag-chatbot/actions/runs/46287167135).

## Run locally or on a GPU notebook

The validated environment was Linux, Python 3.13 and two Tesla T4 GPUs. Windows inference was not reliably validated. Use a compatible CUDA-enabled PyTorch installation and the package versions in [requirements-validated.txt](requirements-validated.txt) as a reference. This snapshot is not a portable lockfile; the older requirements.txt is retained for historical compatibility and is not the validated optimized environment.

```bash
git clone https://github.com/rajadyavath/domain-specific-rag-chatbot.git
cd domain-specific-rag-chatbot
# Install CUDA PyTorch appropriate to your platform first.
# Install the remaining validated packages in your environment.
hf auth login
mkdir -p data/papers
```

Accept the Gemma model terms on Hugging Face and place at least one text-readable PDF in data/papers. Set ADAPTER_PATH to the extracted trained adapter directory if available; omit it for base-only operation. Adapter weights are not included.

```bash
export PDF_DIR=data/papers
export FAISS_INDEX_PATH=indexes/faiss
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for Swagger UI. Call POST /load-llm before asking questions.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Retrieval readiness |
| POST | /load-llm | Load generation and auxiliary models |
| POST | /query | Document question answering |
| POST | /upload | Index a new PDF |
| GET | /documents | List indexed documents |

```bash
curl -X POST http://127.0.0.1:8000/load-llm
curl -X POST http://127.0.0.1:8000/query -H 'Content-Type: application/json' -d '{"question":"What is the purpose of FAISS?","mode":"base","top_k":10,"include_sources":true}'
curl -X POST http://127.0.0.1:8000/upload -F 'file=@paper.pdf'
python -m pytest tests -v
```

## Repository layout

- src/ingestion: PDF extraction and chunking
- src/retrieval: embeddings, vector store and lexical retrieval
- src/pipeline/optimized.py: optimized retrieval, generation and NLI
- src/finetuning: dataset preparation and training utilities
- src/api: FastAPI endpoints and schemas
- tests: regression tests
- results: integration validation evidence

## Limitations and security

NLI status is advisory and returned sources are retrieved context, not guaranteed verified citations. Fine-tuned mode has excessive abstention and can hallucinate. The final test questions were reused across experiments; the benchmark is paper-scoped, not corpus-wide. Production concurrency, public deployment and cold API model loading are not independently validated. The saved adapter and full training/evaluation artifacts are maintained separately. Historical scripts and deployment examples may require updates.

Keep credentials, private PDFs, model weights and generated indexes out of Git. Load only trusted FAISS indexes. The full-stack application includes authentication and private storage controls; additional security hardening, rate limits and production testing are required before public deployment.

## Acknowledgements

Adapted from [chulparyuvraj/rag-document-qa](https://github.com/chulparyuvraj/rag-document-qa), Copyright (c) 2026 Yuvraj Chulpar, under the MIT License. The original copyright and license are preserved in LICENSE. Gemma model weights have separate terms.
