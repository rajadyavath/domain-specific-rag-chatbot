"""
schemas.py — Pydantic request/response models for the FastAPI endpoints.
"""
from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict


from typing import Literal

class QueryRequest(BaseModel):
    mode: Literal["base", "finetuned"] = "base"
    question: str = Field(..., min_length=5, max_length=2000, examples=["What is a technical requirement?"])
    top_k: int = Field(default=10, ge=1, le=20)
    include_sources: bool = Field(default=True)


class SourceDocument(BaseModel):
    reranker_score: Optional[float] = None
    content: str
    source: str
    page: int
    rrf_score: Optional[float] = None


class QueryResponse(BaseModel):
    mode: str = "base"
    verification_status: str = "unverified"
    verification: Optional[dict] = None
    answer: str
    sources: List[SourceDocument] = Field(default_factory=list)
    latency_ms: float


class UploadResponse(BaseModel):
    message: str
    filename: str
    chunks_indexed: int


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    total_chunks: int
