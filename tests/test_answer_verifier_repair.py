"""Focused tests for the NLI verifier without loading external models."""

from types import SimpleNamespace

from langchain_core.documents import Document

from src.pipeline.answer_verifier import AnswerGroundingVerifier


def make_verifier(scores):
    verifier = AnswerGroundingVerifier(entailment_threshold=0.80)
    verifier.tokenizer = object()
    verifier.model = object()
    verifier.entailment_index = 0
    verifier.contradiction_index = 1
    verifier.neutral_index = 2

    def compare(premise, hypothesis):
        return scores.get(hypothesis, {
            "entailment": 0.0,
            "contradiction": 0.0,
            "neutral": 1.0,
        })

    verifier._compare = compare
    return verifier


def test_extract_claims_splits_sentences():
    assert AnswerGroundingVerifier.extract_claims("Fact one. Fact two!") == [
        "Fact one.", "Fact two!"
    ]


def test_supported_claim_returns_source_document():
    doc = Document(
        page_content="Federated learning trains models across clients.",
        metadata={"source": "paper.pdf", "page": 2},
    )
    claim = "Federated learning trains models across clients."
    verifier = make_verifier({
        claim: {"entailment": 0.95, "contradiction": 0.01, "neutral": 0.04}
    })
    result = verifier.verify_answer(claim, [doc])
    assert result["is_supported"] is True
    assert result["supporting_documents"] == [doc]


def test_unsupported_claim_is_rejected():
    doc = Document(page_content="The paper studies federated learning.")
    claim = "The paper proves a 99 percent accuracy improvement."
    verifier = make_verifier({})
    result = verifier.verify_answer(claim, [doc])
    assert result["is_supported"] is False
    assert result["supporting_documents"] == []


def test_mixed_claims_reject_entire_answer():
    doc = Document(page_content="Federated learning trains models across clients.")
    supported = "Federated learning trains models across clients."
    unsupported = "The system guarantees perfect privacy."
    verifier = make_verifier({
        supported: {"entailment": 0.93, "contradiction": 0.02, "neutral": 0.05},
    })
    result = verifier.verify_answer(
        supported + " " + unsupported,
        [doc],
    )
    assert result["is_supported"] is False


def test_citation_and_heading_are_not_claims():
    assert AnswerGroundingVerifier.extract_claims('Answer: Fact one. [Source: paper.pdf, page: 2]') == ['Fact one.']


def test_windows_do_not_combine_unrelated_sources():
    verifier = make_verifier({})
    docs = [Document(page_content='First', metadata={'source':'a.pdf','page':1,'chunk_index':0}),
            Document(page_content='Second', metadata={'source':'b.pdf','page':1,'chunk_index':1})]
    assert len(verifier._evidence_windows(docs)) == 2


def test_windows_use_document_order_not_retrieval_order():
    verifier = make_verifier({})
    docs = [Document(page_content='Second', metadata={'source':'a.pdf','page':1,'chunk_index':1}),
            Document(page_content='First', metadata={'source':'a.pdf','page':1,'chunk_index':0})]
    assert verifier._evidence_windows(docs)[-1][0] == 'First\n\nSecond'
