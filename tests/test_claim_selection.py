from langchain_core.documents import Document
from src.pipeline.rag_chain import RAGPipeline

class Embeddings:
    def embed_query(self, question):
        return [1., 0.]
    def embed_documents(self, texts):
        return [[0., 1.] if 'unrelated' in t else [1., 0.] for t in texts]

def test_partial_claim_selection_preserves_only_relevant_verified_sources():
    p = RAGPipeline()
    p._embeddings = Embeddings()
    docs = [Document(page_content=str(i)) for i in range(3)]
    verification = {'claims': [
        {'claim': 'Supported fact.', 'supported': True, 'evidence_document_indices': [0]},
        {'claim': 'Unsupported fact.', 'supported': False, 'evidence_document_indices': [1]},
        {'claim': 'unrelated fact.', 'supported': True, 'evidence_document_indices': [2]},
    ]}
    assert p._select_claims('question', verification, docs) == (['Supported fact.'], [docs[0]])

def test_fallback_requires_verification():
    p = RAGPipeline()
    p._embeddings = Embeddings()
    doc = Document(page_content='This sentence contains enough words to form a complete factual statement.')
    p._answer_verifier.verify_answer = lambda *args, **kwargs: {'is_supported': False}
    assert p._extractive_fallback('question', [doc]) == ([], [])
