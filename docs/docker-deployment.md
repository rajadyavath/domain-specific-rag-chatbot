# Local Docker deployment

This is a CPU-based retrieval deployment, not a public production service. Live Gemma generation is not connected.

## Prerequisites

Docker Desktop with Linux containers, Docker Compose, Node.js 24/npm, PostgreSQL 16, sufficient memory and storage, and cached models `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2`.

The validated bind mounts are `D:/AI/private-documents`, `D:/AI/private-indexes` and `D:/AI/huggingface/hub` (read-only model cache). Adjust paths for other machines. Populate the model cache before starting the offline backend.

## Database and environment

Create or reuse a PostgreSQL 16 container named `scientific-rag-postgres` with persistent storage. Create `.env.docker` from `.env.docker.example`, using the database container hostname in `DATABASE_URL` and a securely generated JWT secret of at least 32 bytes. Never commit real credentials.

Create the external network and attach PostgreSQL only if not already configured:

```bash
docker network create scientific-rag-network
docker network connect scientific-rag-network scientific-rag-postgres
```

## Build and start

```bash
docker compose config --quiet
docker compose build backend
docker compose run --rm --no-deps backend alembic -c alembic-fullstack.ini upgrade head
docker compose up -d --no-build backend
```

The validated lightweight frontend approach uses PowerShell:

```powershell
cd frontend
$env:VITE_API_URL="/api"
npm.cmd ci
npm.cmd run build
Remove-Item Env:VITE_API_URL
cd ..
```

Stop if any build fails. Package the compiled assets:

```bash
docker build -f deploy/Dockerfile.frontend.local -t domain-specific-rag-chatbot-frontend:latest .
docker compose up -d --no-build
docker compose ps
```

The original multi-stage frontend Dockerfile is retained but its build was interrupted on the development laptop.

## Verify

Open http://localhost:8080/api/health; expect `{"status":"healthy","database":"connected"}`. Open http://localhost:8080, register or sign in, create a conversation, upload and index a text-readable PDF, then search for evidence and inspect page references. Generation is disabled without an inference provider.

Actual evidence: [retrieval screenshot](evidence/docker-rag-retrieval.png).

## Stop

```bash
docker compose stop
```

PostgreSQL is managed separately. Preserve database volumes, private documents and indexes. Fresh-machine installation has not been independently validated.
