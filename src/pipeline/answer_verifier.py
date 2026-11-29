"""
NLI-based answer-grounding verification.

Claims are checked against individual retrieved chunks and adjacent evidence
windows. The verifier never lowers its entailment threshold to accept an answer.
"""

import re
import os
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import torch
from loguru import logger
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class AnswerGroundingVerifier:
    DEFAULT_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
    DEFAULT_ENTAILMENT_THRESHOLD = 0.80

    def __init__(
        self,
        model_name: Optional[str] = None,
        entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
        device: str = "cpu",
        max_evidence_windows: int = 20,
    ):
        if not 0.0 <= entailment_threshold <= 1.0:
            raise ValueError("entailment_threshold must be between 0 and 1.")
        if device != "cpu":
            raise ValueError("The answer verifier is configured to run on CPU.")

        self.model_name = model_name or self.DEFAULT_MODEL
        self.entailment_threshold = entailment_threshold
        self.device = device
        self.max_evidence_windows = max_evidence_windows
        self.tokenizer = None
        self.model = None
        self.entailment_index = None
        self.contradiction_index = None
        self.neutral_index = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self) -> None:
        if self.is_loaded:
            return

        logger.info(f"Loading NLI verification model: {self.model_name}")
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, local_files_only=os.getenv("HF_HUB_OFFLINE", "0") == "1"
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, local_files_only=os.getenv("HF_HUB_OFFLINE", "0") == "1"
        )
        model.to("cpu")
        model.eval()

        labels = {
            int(i): str(label).lower()
            for i, label in model.config.id2label.items()
        }
        self.entailment_index = self._find_label(labels, "entailment")
        self.contradiction_index = self._find_label(labels, "contradiction")
        self.neutral_index = self._find_label(labels, "neutral")
        if None in (
            self.entailment_index,
            self.contradiction_index,
            self.neutral_index,
        ):
            raise RuntimeError(f"Unexpected NLI model labels: {labels}")

        self.tokenizer = tokenizer
        self.model = model
        logger.info("NLI verification model loaded successfully on CPU.")

    @staticmethod
    def _find_label(labels: Dict[int, str], expected: str) -> Optional[int]:
        for index, label in labels.items():
            if expected in label:
                return index
        return None

    @staticmethod
    def extract_claims(answer: str) -> List[str]:
        if not answer or not answer.strip():
            return []
        # Citations are metadata, not factual hypotheses. Strip them before NLI.
        answer = re.sub(r"\[Source:[^\]\n]+\]", "", answer, flags=re.I)
        answer = re.sub(r"(?im)^\s*(?:grounded answer|answer):\s*", "", answer)
        parts = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
        claims = []
        for part in parts:
            claim = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", part).strip()
            claim = claim.strip('"\' ')
            if claim and re.search(r"\w", claim):
                claims.append(claim)
        return claims

    def _compare(self, premise: str, hypothesis: str) -> Dict[str, float]:
        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation="only_first",
            max_length=512,
        )
        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)[0]

        return {
            "contradiction": float(probabilities[self.contradiction_index].item()),
            "entailment": float(probabilities[self.entailment_index].item()),
            "neutral": float(probabilities[self.neutral_index].item()),
        }

    @staticmethod
    def _metadata(document: Any) -> Dict[str, Any]:
        return getattr(document, "metadata", {}) or {}

    def _evidence_windows(self, documents: List[Any]) -> List[Tuple[str, List[int]]]:
        """Build individual and adjacent-passage evidence windows with provenance."""
        windows: List[Tuple[str, List[int]]] = []
        for i, doc in enumerate(documents):
            text = (getattr(doc, "page_content", "") or "").strip()
            if text:
                windows.append((text, [i]))

        # Adjacent pairs allow evidence split across neighboring retrieved chunks.
        for i, j in combinations(range(len(documents)), 2):
            ma, mb = self._metadata(documents[i]), self._metadata(documents[j])
            if not ma.get("source") or ma.get("source") != mb.get("source"):
                continue
            if ma.get("page") != mb.get("page"):
                continue
            ia, ib = ma.get("chunk_index"), mb.get("chunk_index")
            if not isinstance(ia, int) or not isinstance(ib, int) or abs(ia-ib) != 1:
                continue
            a = (getattr(documents[i], "page_content", "") or "").strip()
            b = (getattr(documents[j], "page_content", "") or "").strip()
            if a and b:
                windows.append(((a + "\n\n" + b) if ia < ib else (b + "\n\n" + a), [i, j]))

        return windows[: self.max_evidence_windows]

    def verify_answer(self, answer: str, documents: List[Any]) -> Dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("Answer verifier is not loaded. Call load() first.")

        claims = self.extract_claims(answer)
        if not claims:
            return {
                "is_supported": False,
                "claims": [],
                "supporting_documents": [],
            }

        if not documents:
            return {
                "is_supported": False,
                "claims": [
                    {
                        "claim": c,
                        "supported": False,
                        "entailment_score": 0.0,
                        "source": None,
                        "page": None,
                        "evidence_document_indices": [],
                    }
                    for c in claims
                ],
                "supporting_documents": [],
            }

        windows = self._evidence_windows(documents)
        results = []
        supporting_indices = set()

        for claim in claims:
            best_scores = None
            best_indices: List[int] = []
            best_entailment = -1.0

            for premise, indices in windows:
                scores = self._compare(premise, claim)
                if scores["entailment"] > best_entailment:
                    best_entailment = scores["entailment"]
                    best_scores = scores
                    best_indices = indices

            supported = (
                best_scores is not None
                and best_entailment >= self.entailment_threshold
            )
            if supported:
                supporting_indices.update(best_indices)

            primary_doc = documents[best_indices[0]] if best_indices else None
            metadata = self._metadata(primary_doc) if primary_doc is not None else {}

            item = {
                "claim": claim,
                "supported": supported,
                "entailment_score": max(best_entailment, 0.0),
                "contradiction_score": (
                    best_scores["contradiction"] if best_scores else None
                ),
                "neutral_score": best_scores["neutral"] if best_scores else None,
                "source": metadata.get("source"),
                "page": metadata.get("page"),
                "evidence_document_indices": best_indices,
            }
            results.append(item)
            logger.info(
                "Claim verification: supported={}, entailment={:.4f}",
                supported,
                max(best_entailment, 0.0),
            )

        all_supported = bool(results) and all(x["supported"] for x in results)
        supporting_documents = [
            doc for i, doc in enumerate(documents) if i in supporting_indices
        ]

        if not all_supported:
            logger.warning("Answer rejected: one or more claims lack sufficient support.")
        else:
            logger.info("All extracted answer claims passed NLI verification.")

        return {
            "is_supported": all_supported,
            "claims": results,
            "supporting_documents": supporting_documents,
        }
