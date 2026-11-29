
"""
hybrid_retriever.py

Combines FAISS dense retrieval and BM25 sparse retrieval
using weighted Reciprocal Rank Fusion.
"""

from typing import Dict, List, Tuple

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from loguru import logger

from .vector_store import FAISSVectorStore
from .bm25_retriever import BM25Retriever


class HybridRetriever(BaseRetriever):

    faiss_store: FAISSVectorStore
    bm25_retriever: BM25Retriever

    k: int = 5
    rrf_k: int = 60

    dense_weight: float = 0.6
    sparse_weight: float = 0.4

    class Config:
        arbitrary_types_allowed = True

    @staticmethod
    def _document_key(document: Document) -> Tuple[str, str, str]:
        """Create a stable key for deduplicating retrieved chunks."""

        return (
            str(document.metadata.get("source", "")),
            str(document.metadata.get("page", "")),
            document.page_content,
        )

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun = None,
    ) -> List[Document]:

        if not query or not query.strip():
            return []

        fetch_k = self.k * 3

        # Dense retrieval with actual similarity scores.
        dense_results = self.faiss_store.similarity_search_with_score(
            query,
            k=fetch_k,
        )

        dense_docs = []

        dense_scores: Dict[Tuple[str, str, str], float] = {}

        for document, similarity in dense_results:

            key = self._document_key(document)

            dense_scores[key] = similarity

            document = Document(page_content=document.page_content, metadata=dict(document.metadata))
            document.metadata["dense_similarity"] = round(
                similarity,
                6,
            )

            dense_docs.append(document)

        # Sparse retrieval.
        sparse_docs = self.bm25_retriever.invoke(query)

        fused = self._rrf(
            dense_docs,
            sparse_docs,
        )

        # Retain the best dense score as query-level evidence
        # on every fused document.
        best_dense_similarity = (
            max(dense_scores.values())
            if dense_scores
            else None
        )

        for document in fused:

            document.metadata["best_dense_similarity"] = (
                round(best_dense_similarity, 6)
                if best_dense_similarity is not None
                else None
            )

        results = fused[:self.k]

        logger.debug(
            f"Hybrid retrieval: "
            f"dense={len(dense_docs)}, "
            f"sparse={len(sparse_docs)}, "
            f"fused={len(fused)}, "
            f"returned={len(results)}, "
            f"best_dense_similarity={best_dense_similarity}"
        )

        return results

    def _rrf(
        self,
        dense_docs: List[Document],
        sparse_docs: List[Document],
    ) -> List[Document]:

        scores: Dict[Tuple[str, str, str], float] = {}

        doc_map: Dict[Tuple[str, str, str], Document] = {}

        dense_rank: Dict[Tuple[str, str, str], int] = {}

        sparse_rank: Dict[Tuple[str, str, str], int] = {}

        # Dense ranking.
        for rank, document in enumerate(dense_docs):

            key = self._document_key(document)

            scores[key] = (
                scores.get(key, 0.0)
                + self.dense_weight
                * (1.0 / (self.rrf_k + rank + 1))
            )

            doc_map[key] = document
            dense_rank[key] = rank + 1

        # Sparse ranking.
        for rank, document in enumerate(sparse_docs):

            key = self._document_key(document)

            scores[key] = (
                scores.get(key, 0.0)
                + self.sparse_weight
                * (1.0 / (self.rrf_k + rank + 1))
            )

            if key not in doc_map:
                doc_map[key] = document
            sparse_rank[key] = rank + 1

        sorted_keys = sorted(
            scores,
            key=scores.__getitem__,
            reverse=True,
        )

        results = []

        for key in sorted_keys:

            original = doc_map[key]
            document = Document(page_content=original.page_content, metadata=dict(original.metadata))

            document.metadata["rrf_score"] = round(
                scores[key],
                6,
            )

            document.metadata["dense_rank"] = dense_rank.get(key)

            document.metadata["sparse_rank"] = sparse_rank.get(key)

            results.append(document)

        return results
