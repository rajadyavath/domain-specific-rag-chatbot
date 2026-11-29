
import inspect
import pytest

from langchain_core.documents import Document
from src.pipeline.optimized import (
    OptimizedRAGPipeline,
    assess_evidence,
    is_abstention,
)
from src.api.schemas import QueryRequest


def test_default_api_mode():
    request = QueryRequest(question="What is FAISS?")
    assert request.mode == "base"
    assert request.top_k == 10


def test_invalid_api_mode():
    with pytest.raises(ValueError):
        QueryRequest(
            question="What is FAISS?",
            mode="invalid"
        )


@pytest.mark.parametrize("k", [0, 100])
def test_invalid_top_k(k):
    with pytest.raises(ValueError):
        QueryRequest(
            question="What is FAISS?",
            top_k=k
        )


def test_pipeline_default_mode():
    signature = inspect.signature(
        OptimizedRAGPipeline.query
    )
    assert signature.parameters["mode"].default == "base"


def test_generation_budget():
    signature = inspect.signature(
        OptimizedRAGPipeline.generate_raw_v2
    )
    assert signature.parameters[
        "max_new_tokens"
    ].default == 128


def test_context_budget():
    signature = inspect.signature(
        OptimizedRAGPipeline.prepare_shared_context
    )
    assert signature.parameters[
        "token_budget"
    ].default == 896


def test_abstention_detection():
    assert is_abstention(
        "I could not find a sufficiently relevant "
        "answer in the provided documents."
    )
    assert not is_abstention("Orion-742")


def test_supported_evidence():
    result = assess_evidence(
        {"predicted_abstention": False},
        {"claims": [
            {"entailment": 0.95, "contradiction": 0.01}
        ]}
    )
    assert result == "supported"


def test_uncertain_evidence():
    result = assess_evidence(
        {"predicted_abstention": False},
        {"claims": [
            {"entailment": 0.30, "contradiction": 0.10}
        ]}
    )
    assert result == "uncertain"


def test_abstained_evidence():
    result = assess_evidence(
        {"predicted_abstention": True},
        None
    )
    assert result == "abstained"


def test_context_respects_budget():
    pipeline = object.__new__(OptimizedRAGPipeline)

    pipeline.build_training_prompt = lambda q, c: c
    pipeline.build_extraction_prompt = lambda q, c: c
    pipeline.count_tokens = lambda text: len(text.split())

    documents = [
        Document(page_content="FAISS vector search"),
        Document(page_content=" ".join(["long"] * 100)),
        Document(page_content="BM25 lexical search")
    ]

    context, selected = pipeline.prepare_shared_context(
        "What is retrieval?",
        documents,
        token_budget=6
    )

    assert len(selected) == 2
    assert len(context.split()) == 6
    assert "FAISS" in context
    assert "BM25" in context
