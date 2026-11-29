
"""
bm25_retriever.py

Sparse keyword retrieval using BM25Okapi.
Documents without query-term overlap are excluded.
"""

from typing import List

import re

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from rank_bm25 import BM25Okapi
from loguru import logger


class BM25Retriever(BaseRetriever):

    documents: List[Document]
    bm25: object
    k: int = 5

    class Config:
        arbitrary_types_allowed = True

    @classmethod
    def from_documents(
        cls,
        documents: List[Document],
        k: int = 5,
    ) -> "BM25Retriever":

        if not documents:
            raise ValueError("BM25 requires at least one document.")

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        tokenized_corpus = [
            cls._tokenize(document.page_content) or ["__empty__"]
            for document in documents
        ]

        bm25 = BM25Okapi(tokenized_corpus)

        logger.info(
            f"BM25 index built on {len(documents)} documents."
        )

        return cls(
            documents=documents,
            bm25=bm25,
            k=k,
        )

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun = None,
    ) -> List[Document]:

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        query_token_set = set(query_tokens)

        scores = self.bm25.get_scores(query_tokens)

        candidates = []

        for index, score in enumerate(scores):

            document = self.documents[index]

            document_tokens = set(
                self._tokenize(document.page_content)
            )

            # Reject documents with no lexical overlap.
            if not query_token_set.intersection(document_tokens):
                continue

            candidates.append(
                (index, float(score))
            )

        candidates.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        results = []

        for index, score in candidates[:self.k]:

            original = self.documents[index]
            document = Document(page_content=original.page_content, metadata=dict(original.metadata))

            document.metadata["bm25_score"] = score

            results.append(document)

        logger.debug(
            f"BM25 returned {len(results)} documents "
            f"from {len(self.documents)} indexed chunks."
        )

        return results

    @staticmethod
    def _tokenize(text: str) -> List[str]:

        return re.findall(
            r"[a-z0-9]+",
            text.lower(),
        )
