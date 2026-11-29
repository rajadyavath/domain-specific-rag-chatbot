
"""
vector_store.py

Builds, saves, loads, and searches a FAISS vector index.
Supports incremental updates and normalized-vector similarity scoring.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import faiss
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from loguru import logger


class FAISSVectorStore:
    """Manages the FAISS dense vector index."""

    def __init__(self, embedding_model: HuggingFaceEmbeddings):
        self.embedding_model = embedding_model
        self._index: Optional[FAISS] = None

    def build(self, chunks: List[Document], batch_size: int = 256) -> None:
        """Create a FAISS index from document chunks."""
        if not chunks:
            raise ValueError("Cannot build a FAISS index without document chunks.")

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        logger.info(f"Building FAISS index from {len(chunks)} chunks...")

        self._index = FAISS.from_documents(
            chunks[:batch_size],
            self.embedding_model,
        )

        for i in range(batch_size, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            self._index.add_documents(batch)
            logger.debug(
                f"Indexed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks"
            )

        logger.info("FAISS index built successfully.")

    def add_documents(self, new_chunks: List[Document]) -> None:
        """Incrementally add documents to the existing index."""
        if self._index is None:
            raise RuntimeError("Index not initialized. Call build() first.")

        if not new_chunks:
            return

        self._index.add_documents(new_chunks)
        logger.info(f"Added {len(new_chunks)} new chunks to the index.")

    def save(self, index_path: str) -> None:
        """Save the FAISS index to disk."""
        if self._index is None:
            raise RuntimeError("Cannot save an uninitialized FAISS index.")

        Path(index_path).mkdir(parents=True, exist_ok=True)
        self._index.save_local(index_path)
        logger.info(f"FAISS index saved to {index_path}")

    def load(self, index_path: str) -> None:
        """Load an existing FAISS index from disk."""
        path = Path(index_path)

        if not path.exists():
            raise FileNotFoundError(f"FAISS index directory not found: {index_path}")

        self._index = FAISS.load_local(
            str(path),
            self.embedding_model,
            allow_dangerous_deserialization=True,
        )

        logger.info(f"FAISS index loaded from {index_path}")

    def _distance_to_cosine_similarity(self, score: float) -> float:
        """
        Convert FAISS scores to cosine similarity.

        This conversion assumes normalized embedding vectors.
        For normalized vectors:
            squared L2 distance = 2 - 2 * cosine similarity
        Therefore:
            cosine similarity = 1 - squared L2 distance / 2
        """
        if self._index is None:
            raise RuntimeError("Index not initialized.")

        metric_type = self._index.index.metric_type

        if metric_type == faiss.METRIC_L2:
            similarity = 1.0 - (float(score) / 2.0)

        elif metric_type == faiss.METRIC_INNER_PRODUCT:
            similarity = float(score)

        else:
            raise ValueError(
                f"Unsupported FAISS metric type: {metric_type}"
            )

        return max(-1.0, min(1.0, similarity))

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 5,
    ) -> List[Tuple[Document, float]]:
        """
        Return documents with cosine similarity scores.

        Higher similarity means a closer semantic match.
        """
        if self._index is None:
            raise RuntimeError("Index not initialized. Call build() or load().")

        if not query or not query.strip():
            return []

        if k <= 0:
            return []

        results = self._index.similarity_search_with_score(
            query,
            k=k,
        )

        scored_results = []

        for document, raw_score in results:
            similarity = self._distance_to_cosine_similarity(raw_score)

            scored_results.append(
                (document, similarity)
            )

        return scored_results

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[Document]:
        """
        Return documents whose cosine similarity meets the threshold.

        score_threshold is now applied instead of being ignored.
        """
        if not -1.0 <= score_threshold <= 1.0:
            raise ValueError(
                "score_threshold must be between -1.0 and 1.0."
            )

        scored_results = self.similarity_search_with_score(
            query,
            k=k,
        )

        return [
            document
            for document, similarity in scored_results
            if similarity >= score_threshold
        ]

    def as_retriever(self, k: int = 5):
        """Return a LangChain-compatible retriever."""
        if self._index is None:
            raise RuntimeError("Index not initialized.")

        return self._index.as_retriever(
            search_kwargs={"k": k}
        )
