
"""
main.py — FastAPI REST API for the RAG Document QA System.

Endpoints:
  GET  /health       — retrieval index readiness
  POST /load-llm     — load the language model on demand
  POST /query        — ask questions over indexed papers
  POST /upload       — upload and index a new PDF
  GET  /documents    — list indexed documents

Run locally:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from dotenv import load_dotenv

from .schemas import (
    QueryRequest,
    QueryResponse,
    SourceDocument,
    UploadResponse,
    HealthResponse,
)
from ..pipeline.optimized import OptimizedRAGPipeline as RAGPipeline

load_dotenv()

# ---------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------

app = FastAPI(
    title="RAG Document QA API",
    description=(
        "Domain-specific document question answering "
        "with hybrid retrieval and a language model."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:3000,http://127.0.0.1:3000",
        ).split(",")
        if origin.strip()
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------
# Global pipeline instance
# ---------------------------------------------------------------------

rag: RAGPipeline = None


# ---------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    """
    Initialize embeddings, FAISS and hybrid retrieval.
    Do not load the LLM during startup.
    """
    global rag

    logger.info("Initializing RAG retrieval pipeline...")

    rag = RAGPipeline(
        index_path=os.getenv("FAISS_INDEX_PATH", "indexes/faiss"),
        top_k=10,
        adapter_path=os.getenv("ADAPTER_PATH") or None,
        max_new_tokens=128,
    )

    pdf_dir = os.getenv("PDF_DIR", "data/papers")

    try:
        rag.build_index(
            pdf_dir=pdf_dir,
            save_index=True,
            load_llm=False,
        )
        logger.info(
            "Retrieval index initialized. LLM has not been loaded."
        )
    except Exception:
        logger.exception("RAG retrieval initialization failed")
        raise


# ---------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health():
    """Check retrieval index readiness."""

    ready = rag is not None and rag.is_index_ready

    return HealthResponse(
        status="healthy" if ready else "not_ready",
        index_loaded=ready,
        total_chunks=len(rag._chunks) if rag is not None else 0,
    )


# ---------------------------------------------------------------------
# Load LLM endpoint
# ---------------------------------------------------------------------

@app.post("/load-llm")
async def load_llm():
    """Load the language model on demand."""

    if rag is None or not rag.is_index_ready:
        raise HTTPException(
            status_code=503,
            detail="Retrieval index is not initialized.",
        )

    if rag.is_ready:
        return {"message": "LLM is already loaded."}

    try:
        logger.info("Loading language model...")
        rag.load_llm()

        return {
            "message": "LLM loaded successfully."
        }

    except Exception as exc:
        logger.exception("LLM loading failed")

        raise HTTPException(
            status_code=500,
            detail="LLM loading failed. Check server logs.",
        ) from exc


# ---------------------------------------------------------------------
# Query endpoint
# ---------------------------------------------------------------------

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Retrieve relevant documents and generate an answer."""

    if rag is None or not rag.is_index_ready:
        raise HTTPException(
            status_code=503,
            detail="Retrieval index is not initialized.",
        )

    if not rag.is_ready:
        raise HTTPException(
            status_code=503,
            detail="LLM not loaded. Call POST /load-llm first.",
        )

    start = time.perf_counter()

    try:
        result = rag.query(request.question, top_k=request.top_k, mode=request.mode)

    except Exception as exc:
        logger.exception("Question answering failed")

        raise HTTPException(
            status_code=500,
            detail="Question answering failed. Check server logs.",
        ) from exc

    latency_ms = (time.perf_counter() - start) * 1000

    sources = []

    if request.include_sources:
        for doc in result.get("source_documents", []):
            sources.append(
                SourceDocument(
                    content=doc.page_content[:500],
                    source=doc.metadata.get("source", "unknown"),
                    page=doc.metadata.get("page", 0),
                    reranker_score=doc.metadata.get("reranker_score"),
                    rrf_score=doc.metadata.get("rrf_score"),
                )
            )

    logger.info(
        f"Query answered in {latency_ms:.1f} ms"
    )

    return QueryResponse(
        answer=result["result"],
        mode=result["mode"],
        verification_status=result["verification_status"],
        verification=(
            result.get("verification")
            if request.include_sources else None
        ),
        sources=sources,
        latency_ms=round(latency_ms, 2),
    )


# ---------------------------------------------------------------------
# PDF upload endpoint
# ---------------------------------------------------------------------

@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF and add its chunks to the retrieval index."""

    if rag is None or not rag.is_index_ready:
        raise HTTPException(
            status_code=503,
            detail="Retrieval index is not initialized.",
        )

    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are accepted.",
        )

    max_upload_bytes = (
        int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024
    )

    content = await file.read(max_upload_bytes + 1)

    if len(content) > max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail="PDF exceeds the configured upload limit.",
        )

    if not content.startswith(b"%PDF"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid PDF.",
        )

    upload_dir = Path(os.getenv("PDF_DIR", "data/papers"))
    upload_dir.mkdir(parents=True, exist_ok=True)

    original_name = Path(file.filename).name
    safe_filename = f"{uuid.uuid4().hex}_{original_name}"

    save_path = upload_dir / safe_filename
    save_path.write_bytes(content)

    try:
        from ..ingestion.pdf_loader import PDFLoader
        from ..ingestion.chunker import ResearchPaperChunker

        pages = PDFLoader(source_dir=None).load_file(
            str(save_path)
        )

        new_chunks = ResearchPaperChunker().chunk(pages)

        if not new_chunks:
            raise HTTPException(
                status_code=422,
                detail="No extractable text found in the PDF.",
            )

        indexed_count = rag.add_documents(
            new_chunks,
            save_index=True,
        )

    except HTTPException:
        save_path.unlink(missing_ok=True)
        raise

    except Exception as exc:
        save_path.unlink(missing_ok=True)
        logger.exception("PDF ingestion failed")

        raise HTTPException(
            status_code=500,
            detail="PDF ingestion failed. Check server logs.",
        ) from exc

    logger.info(
        f"Indexed {safe_filename}: {indexed_count} chunks"
    )

    return UploadResponse(
        message="PDF uploaded and indexed successfully.",
        filename=safe_filename,
        chunks_indexed=indexed_count,
    )


# ---------------------------------------------------------------------
# Documents endpoint
# ---------------------------------------------------------------------

@app.get("/documents")
async def list_documents():
    """List all indexed research papers."""

    if rag is None or not rag._chunks:
        return {
            "documents": [],
            "total": 0,
        }

    sources = sorted(
        {
            chunk.metadata.get("source", "unknown")
            for chunk in rag._chunks
        }
    )

    return {
        "documents": sources,
        "total": len(sources),
    }
