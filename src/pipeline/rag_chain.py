"""
RAG pipeline for research-paper question answering.

Architecture:
PDF ingestion -> MiniLM embeddings (CPU) -> FAISS + BM25 -> RRF
-> relevance gate -> TinyLlama generation (CUDA) -> NLI verification (CPU).
"""

import os
import re
from pathlib import Path
from typing import List, Optional

import torch
from loguru import logger
from langchain_core.documents import Document
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline

from .prompt_templates import RAG_PROMPT
from .answer_verifier import AnswerGroundingVerifier
from ..ingestion.pdf_loader import PDFLoader
from ..ingestion.chunker import ResearchPaperChunker
from ..retrieval.embeddings import get_embedding_model
from ..retrieval.vector_store import FAISSVectorStore
from ..retrieval.bm25_retriever import BM25Retriever
from ..retrieval.hybrid_retriever import HybridRetriever


class RAGPipeline:
    ABSTENTION_RESPONSE = (
        "I could not find a sufficiently relevant answer "
        "in the provided documents."
    )

    def __init__(
        self,
        embedding_model_name: Optional[str] = None,
        llm_model_name: Optional[str] = None,
        adapter_path: Optional[str] = None,
        index_path: str = "indexes/faiss",
        device: str = "auto",
        top_k: int = 10,
        relevance_threshold: Optional[float] = None,
        entailment_threshold: float = 0.80,
        verifier_model_name: Optional[str] = None,
        max_new_tokens: int = 180,
        regeneration_attempts: int = 1,
    ):
        self.embedding_model_name = (
            embedding_model_name
            or os.getenv(
                "EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            )
        )
        self.llm_model_name = (
            llm_model_name
            or os.getenv(
                "BASE_LLM",
                "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            )
        )
        # The previously used Mistral adapter is not compatible with TinyLlama.
        self.adapter_path = adapter_path or os.getenv("FINETUNED_ADAPTER_PATH") or None
        self.index_path = index_path
        self.device = device
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        self.regeneration_attempts = max(0, int(regeneration_attempts))

        if relevance_threshold is None:
            relevance_threshold = float(
                os.getenv("RAG_MIN_COSINE_SIMILARITY", "0.40")
            )
        if not -1.0 <= relevance_threshold <= 1.0:
            raise ValueError("relevance_threshold must be between -1.0 and 1.0.")
        self.relevance_threshold = relevance_threshold

        self._embeddings = None
        self._faiss_store = None
        self._bm25 = None
        self._hybrid_retriever = None
        self._llm_pipeline = None
        self._tokenizer = None
        self._answer_verifier = AnswerGroundingVerifier(
            model_name=verifier_model_name,
            entailment_threshold=entailment_threshold,
            device="cpu",
        )
        self._chunks: List[Document] = []

    @property
    def is_index_ready(self) -> bool:
        return self._faiss_store is not None and self._hybrid_retriever is not None

    @property
    def is_ready(self) -> bool:
        return (
            self.is_index_ready
            and self._llm_pipeline is not None
            and self._tokenizer is not None
            and self._answer_verifier.is_loaded
        )

    def build_index(
        self,
        pdf_dir="data/papers",
        save_index=True,
        force_rebuild=False,
        load_llm=False,
    ):
        logger.info("Initializing embedding model on CPU...")
        self._embeddings = get_embedding_model(
            self.embedding_model_name,
            device="cpu",
        )
        self._faiss_store = FAISSVectorStore(self._embeddings)

        index_exists = Path(self.index_path).exists()
        if index_exists and not force_rebuild:
            logger.info("Loading existing FAISS index...")
            self._faiss_store.load(self.index_path)
            self._chunks = list(
                self._faiss_store._index.docstore._dict.values()
            )
        else:
            logger.info("Building a new FAISS index...")
            pages = PDFLoader(source_dir=pdf_dir).load_all()
            self._chunks = ResearchPaperChunker(
                chunk_size=512,
                chunk_overlap=64,
            ).chunk(pages)
            if not self._chunks:
                raise ValueError(f"No document chunks found in: {pdf_dir}")
            self._faiss_store.build(self._chunks)
            if save_index:
                self._faiss_store.save(self.index_path)

        if not self._chunks:
            raise ValueError("FAISS index loaded, but no document chunks were found.")

        self._rebuild_retrievers()
        logger.info("Retrieval index ready: {} chunks", len(self._chunks))
        logger.info("Relevance threshold: {}", self.relevance_threshold)

        if load_llm:
            self.load_llm()

    def _rebuild_retrievers(self):
        if not self._chunks:
            raise RuntimeError("Cannot initialize retrievers without documents.")
        self._bm25 = BM25Retriever.from_documents(self._chunks, k=self.top_k)
        self._hybrid_retriever = HybridRetriever(
            faiss_store=self._faiss_store,
            bm25_retriever=self._bm25,
            k=self.top_k,
        )
        logger.info("BM25 and hybrid retrievers initialized.")

    def add_documents(self, documents: List[Document], save_index=True) -> int:
        if not self.is_index_ready:
            raise RuntimeError("Initialize the retrieval index first.")
        if not documents:
            return 0
        self._faiss_store.add_documents(documents)
        self._chunks.extend(documents)
        self._rebuild_retrievers()
        if save_index:
            self._faiss_store.save(self.index_path)
        return len(documents)

    def load_llm(self):
        if self._llm_pipeline is None:
            logger.info("Loading language model...")
            self._llm_pipeline = self._load_llm()
            logger.info("Language model loaded successfully.")
        if not self._answer_verifier.is_loaded:
            logger.info("Loading answer-grounding verifier on CPU...")
            self._answer_verifier.load()
        if not self.is_ready:
            raise RuntimeError("Model initialization finished, but pipeline is not ready.")
        logger.info("RAG pipeline is fully ready.")

    def _load_llm(self) -> HuggingFacePipeline:
        logger.info("Loading model: {}", self.llm_model_name)
        gemma = self.llm_model_name.lower().startswith("google/gemma-2-")
        cache = {"cache_dir": os.environ["GEMMA_CACHE_DIR"]} if gemma and os.getenv("GEMMA_CACHE_DIR") else {}
        tokenizer = AutoTokenizer.from_pretrained(
            self.llm_model_name,
            local_files_only=os.getenv("HF_HUB_OFFLINE", "0") == "1",
            **cache,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if gemma and self.device != "cpu" and os.getenv("GEMMA_ISOLATED", "1") == "1":
            from .gemma_client import GemmaClient
            self._tokenizer = tokenizer
            return GemmaClient(self.llm_model_name, cache.get("cache_dir", os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub"))), self.adapter_path)

        options = dict(
            torch_dtype=torch.float16 if torch.cuda.is_available() and self.device != "cpu" else torch.float32,
            device_map=self.device,
            low_cpu_mem_usage=True,
            local_files_only=os.getenv("HF_HUB_OFFLINE", "0") == "1",
            **cache,
        )
        if gemma and torch.cuda.is_available() and self.device != "cpu":
            options.update(
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                ),
                device_map={"": 0} if self.device == "auto" else self.device,
                attn_implementation="eager",
            )
        model = AutoModelForCausalLM.from_pretrained(self.llm_model_name, **options)
        if self.adapter_path:
            from peft import PeftConfig, PeftModel
            config = PeftConfig.from_pretrained(self.adapter_path)
            if config.base_model_name_or_path != self.llm_model_name:
                raise ValueError("Adapter base model does not match BASE_LLM")
            model = PeftModel.from_pretrained(model, self.adapter_path)
        model.eval()
        self._tokenizer = tokenizer
        generation_pipe = pipeline(
            task="text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            repetition_penalty=1.08,
            return_full_text=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        return HuggingFacePipeline(pipeline=generation_pipe)

    def _get_best_dense_similarity(
        self,
        documents: List[Document],
    ) -> Optional[float]:
        scores = []
        for document in documents:
            score = document.metadata.get("dense_similarity")
            if score is not None:
                scores.append(float(score))
        return max(scores) if scores else None

    def _is_relevant(self, documents: List[Document]) -> bool:
        if not documents:
            return False
        best_similarity = self._get_best_dense_similarity(documents)
        if best_similarity is None:
            logger.warning("No dense similarity score available; rejecting query.")
            return False
        logger.info(
            "Best dense similarity: {:.4f}; required threshold: {:.4f}",
            best_similarity,
            self.relevance_threshold,
        )
        return best_similarity >= self.relevance_threshold

    @staticmethod
    def _is_bibliography_chunk(document: Document) -> bool:
        """
        Detect chunks that are clearly part of a bibliography.

        This is intentionally conservative: normal prose containing grouped
        citations such as [17,24] is retained.
        """
        text = (document.page_content or "").strip()
        if not text:
            return True

        # A standalone bibliography heading at the start of a chunk.
        if re.match(
            r"(?is)^(?:references|bibliography|literature cited|works cited)\b",
            text,
        ):
            return True

        # Numbered bibliography records, e.g. "[35] A. Dunn, ...".
        # Common numbered references begin with an author initial, e.g.
        # "[35] A. Dunn, ...", or a surname followed by a comma.
        # Match the punctuation after initials explicitly; matching only
        # letters after the first capital misses names such as "A. Dunn".
        reference_entry = re.compile(
            r"(?m)^\s*\[\d{1,3}\]\s+(?:[A-Z]\.\s+|[A-Z][A-Za-z'’\-]+,\s*)"
        )
        entries = reference_entry.findall(text)

        # Multiple entries are strong evidence of a references chunk.
        if len(entries) >= 2:
            return True

        # A chunk beginning with a numbered reference is also likely a
        # bibliography continuation after PDF chunking.
        if re.match(
            r"^\s*\[\d{1,3}\]\s+(?:[A-Z]\.\s+|[A-Z][A-Za-z'’\-]+,\s*)",
            text,
        ):
            return True

        return False

    def _filter_evidence_documents(
        self,
        documents: List[Document],
    ) -> List[Document]:
        """Exclude bibliography chunks from answer generation and verification."""
        filtered = [
            doc for doc in documents
            if not self._is_bibliography_chunk(doc)
        ]
        removed = len(documents) - len(filtered)
        if removed:
            logger.info(
                "Excluded {} bibliography-only chunk(s) from answer evidence.",
                removed,
            )
        return filtered

    def _format_context(self, documents: List[Document]) -> str:
        parts = []
        for doc in documents:
            source = Path(str(doc.metadata.get("source", "unknown"))).name
            page = doc.metadata.get("page", "unknown")
            parts.append(
                f"Source: {source} | Page: {page}\n{doc.page_content}"
            )
        return "\n\n".join(parts)

    def _generate(self, question: str, context: str, rejected_claims=None) -> str:
        prompt_text = RAG_PROMPT.format(context=context, question=question)

        # Put retry guidance BEFORE the evidence and final answer cue.
        # Appending it after "GROUNDED ANSWER:" makes small chat models
        # reproduce the instructions instead of answering the question.
        if rejected_claims:
            if self.llm_model_name.lower().startswith("google/gemma-2-"):
                rejected_claims = [c[:300] for c in rejected_claims[:3]]
            retry_instruction = (
                "RETRY INSTRUCTIONS:\n"
                "The previous draft included unsupported claims. Do not repeat "
                "the claims listed below. Use only direct evidence from the "
                "DOCUMENT CONTEXT. Write at most two short factual sentences. "
                "Do not mention these instructions. If the context does not "
                "directly answer the question, return exactly: "
                "I could not find a direct answer in the provided documents.\n"
                "Unsupported claims to avoid:\n- "
                + "\n- ".join(rejected_claims)
                + "\n\n"
            )
            marker = "DOCUMENT CONTEXT:"
            if marker in prompt_text:
                prompt_text = prompt_text.replace(
                    marker,
                    retry_instruction + marker,
                    1,
                )
            else:
                # Defensive fallback: keep retry guidance before the answer cue.
                marker = "GROUNDED ANSWER:"
                if marker in prompt_text:
                    prompt_text = prompt_text.replace(
                        marker,
                        retry_instruction + marker,
                        1,
                    )
                else:
                    prompt_text = retry_instruction + prompt_text

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a conservative research-paper assistant. "
                    "The supplied excerpts are the only source of truth. "
                    "Never infer missing details. A short answer or abstention "
                    "is better than an unsupported answer."
                ),
            },
            {"role": "user", "content": prompt_text},
        ]
        gemma = self.llm_model_name.lower().startswith("google/gemma-2-")
        if gemma:
            messages = [{"role": "user", "content": messages[0]["content"] + "\n\n" + prompt_text}]
        formatted = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        if gemma and len(self._tokenizer.encode(formatted, add_special_tokens=False)) > 2048:
            raise ValueError("Gemma prompt exceeds 2048 input tokens; shorten the question or context.")
        response = self._llm_pipeline.pipeline(
            formatted,
            max_new_tokens=min(self.max_new_tokens, 128) if gemma else self.max_new_tokens,
            do_sample=False,
            repetition_penalty=1.08,
            return_full_text=False,
        )
        return response[0]["generated_text"].strip()

    def _select_claims(self, question, verification, documents):
        """Keep only individually supported, question-relevant claims with provenance."""
        import numpy as np
        claims = [c for c in verification["claims"] if c["supported"]
                  and c["evidence_document_indices"]]
        if not claims:
            return [], []
        q = np.asarray(self._embeddings.embed_query(question))
        vectors = self._embeddings.embed_documents([c["claim"] for c in claims])
        selected, indices = [], set()
        for claim, vector in zip(claims, vectors):
            v = np.asarray(vector)
            similarity = float(np.dot(q, v) / max(np.linalg.norm(q)*np.linalg.norm(v), 1e-12))
            if similarity >= self.relevance_threshold and claim["claim"] not in selected:
                selected.append(claim["claim"])
                indices.update(claim["evidence_document_indices"])
        return selected, [d for i, d in enumerate(documents) if i in indices]

    def _extractive_fallback(self, question, documents):
        """Return relevant complete verbatim sentences, still subject to NLI."""
        candidates = []
        for doc in documents:
            text = re.sub(r"(?<=\w)-\n(?=\w)", "", doc.page_content)
            text = " ".join(text.split())
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                if (sentence and sentence[0].isupper() and sentence.endswith(".")
                        and 8 <= len(sentence.split()) <= 65
                        and not re.match(r"^(?:Fig\.|Table |References|[A-Z]\.)", sentence)):
                    candidates.append((sentence, doc))
        if not candidates:
            return [], []
        import numpy as np
        q = np.asarray(self._embeddings.embed_query(question))
        vectors = self._embeddings.embed_documents([s for s, _ in candidates])
        scores = [float(np.dot(q, v) / max(np.linalg.norm(q)*np.linalg.norm(v), 1e-12)) for v in vectors]
        selected, sources = [], []
        for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:8]:
            if scores[i] < self.relevance_threshold:
                break
            sentence, doc = candidates[i]
            if sentence in selected:
                continue
            verification = self._answer_verifier.verify_answer(sentence, [doc])
            if verification["is_supported"]:
                selected.append(sentence)
                if doc not in sources:
                    sources.append(doc)
            if len(selected) == 3:
                break
        return selected, sources

    def query(self, question: str, top_k: Optional[int] = None) -> dict:
        if not self.is_ready:
            raise RuntimeError(
                "RAG pipeline is not ready. Initialize the index and load models first."
            )
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        question = question.strip()
        logger.info("Processing question: {}", question)
        retrieved_docs = self.get_context(question, top_k=top_k)

        if not self._is_relevant(retrieved_docs):
            return {
                "result": self.ABSTENTION_RESPONSE,
                "source_documents": [],
            }

        # Apply the same evidence filter to generation and NLI verification.
        source_docs = self._filter_evidence_documents(retrieved_docs)
        if not source_docs or not self._is_relevant(source_docs):
            logger.warning(
                "Retrieved results contained no usable research-paper evidence."
            )
            return {
                "result": self.ABSTENTION_RESPONSE,
                "source_documents": [],
            }

        generation_docs = source_docs
        if self.llm_model_name.lower().startswith("google/gemma-2-"):
            # Keep whole evidence chunks, leaving room for instructions and retry.
            budget = 1200
            kept = []
            for doc in source_docs:
                candidate = self._format_context(kept + [doc])
                if len(self._tokenizer.encode(candidate, add_special_tokens=False)) <= budget:
                    kept.append(doc)
            generation_docs = kept
            if not generation_docs:
                return {"result": self.ABSTENTION_RESPONSE, "source_documents": []}
        context = self._format_context(generation_docs)
        rejected_claims = None
        best_claims, best_docs = [], []

        for attempt in range(self.regeneration_attempts + 1):
            answer = self._generate(
                question=question,
                context=context,
                rejected_claims=rejected_claims,
            )

            if not answer or answer.strip() in {
                self.ABSTENTION_RESPONSE,
                "I could not find a direct answer in the provided documents.",
            }:
                break

            # Never expose model-invented citation labels; return verified sources separately.
            answer = re.sub(r"\[Source:[^\]\n]+\]", "", answer, flags=re.I).strip()
            verification = self._answer_verifier.verify_answer(
                answer=answer,
                documents=source_docs,
            )
            claims, verified_docs = self._select_claims(question, verification, source_docs)
            if len(claims) > len(best_claims):
                best_claims, best_docs = claims, verified_docs
            if verification["is_supported"] and claims:
                return {"result": answer, "source_documents": verification["supporting_documents"]}

            rejected_claims = [
                item["claim"]
                for item in verification["claims"]
                if not item["supported"]
            ]
            logger.warning(
                "Answer failed NLI verification on attempt {}: {}",
                attempt + 1,
                rejected_claims,
            )

        if best_claims:
            return {"result": " ".join(best_claims), "source_documents": best_docs}
        claims, docs = self._extractive_fallback(question, source_docs)
        if claims:
            return {"result": "Evidence excerpts:\n" + "\n".join(claims), "source_documents": docs}
        return {
            "result": self.ABSTENTION_RESPONSE,
            "source_documents": [],
        }

    def get_context(self, question: str, top_k: Optional[int] = None) -> List[Document]:
        if not self.is_index_ready:
            raise RuntimeError("Initialize the retrieval index first.")
        if not question or not question.strip():
            return []
        k = self.top_k if top_k is None else top_k
        if not 1 <= k <= 20:
            raise ValueError("top_k must be between 1 and 20")
        retriever = HybridRetriever(faiss_store=self._faiss_store,
            bm25_retriever=BM25Retriever.from_documents(self._chunks, k=k * 3), k=k)
        return retriever.invoke(question.strip())
