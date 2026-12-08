"""Private, database-authorized retrieval. Single-process development service."""
import hashlib
import json
import os
import re
import threading
import uuid
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from .models import Document

# Serialize indexing, retrieval and deletion within one API process.
index_lock = threading.RLock()
MAX_CHUNKS = 10000


def index_path(doc):
    root = os.getenv('INDEX_STORAGE_DIR')
    if not root or not Path(root).is_absolute():
        raise HTTPException(503, 'Private index storage not configured')
    return Path(root) / str(doc.user_id) / (doc.storage_key + '.json')


def remove_index(doc):
    if os.getenv('INDEX_STORAGE_DIR'):
        index_path(doc).unlink(missing_ok=True)


class RetrievalEngine:
    def __init__(self):
        from sentence_transformers import SentenceTransformer, CrossEncoder
        self.embedding = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu', local_files_only=True)
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cpu')

    def build(self, path, doc):
        from src.ingestion.pdf_loader import PDFLoader
        from src.ingestion.chunker import ResearchPaperChunker
        pages = PDFLoader(min_page_chars=1).load_file(str(path))
        chunks = ResearchPaperChunker(512, 64).chunk(pages)
        if not chunks or len(chunks) > MAX_CHUNKS:
            raise ValueError('No extractable text or chunk limit exceeded')
        rows = [{'content': c.page_content, 'page': c.metadata['page']} for c in chunks]
        vectors = self.embedding.encode([r['content'] for r in rows], normalize_embeddings=True, batch_size=16)
        return {'rows': rows, 'vectors': vectors.tolist()}

    def search(self, question, rows, vectors, top_k):
        import numpy as np
        import faiss
        from rank_bm25 import BM25Okapi
        matrix = np.asarray(vectors, dtype='float32')
        if matrix.shape != (len(rows), 384) or not np.isfinite(matrix).all():
            raise ValueError('Invalid index vectors')
        index = faiss.IndexFlatIP(384)
        index.add(matrix)
        query = self.embedding.encode([question], normalize_embeddings=True).astype('float32')
        n = min(30, len(rows))
        _, ids = index.search(query, n)
        tokens = lambda s: re.findall(r'\w+', s.lower()) or ['']
        bm = BM25Okapi([tokens(r['content']) for r in rows])
        sparse = np.argsort(-bm.get_scores(tokens(question)), kind='stable')[:n]
        fused = {}
        for ranking in (ids[0], sparse):
            for rank, i in enumerate(ranking, 1):
                i = int(i)
                fused[i] = fused.get(i, 0) + 1 / (60 + rank)
        candidates = sorted(fused, key=lambda i: (-fused[i], i))[:30]
        scores = self.reranker.predict([(question, rows[i]['content']) for i in candidates], batch_size=16)
        ranked = sorted(zip(candidates, scores), key=lambda p: (-float(p[1]), p[0]))[:top_k]
        return [{**rows[i], 'rrf_score': fused[i], 'reranker_score': float(score)} for i, score in ranked]


class SearchInput(BaseModel):
    question: str = Field(min_length=5, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=20)


_engine = None


def get_engine():
    global _engine
    if _engine is None or not isinstance(_engine, RetrievalEngine):
        _engine = RetrievalEngine()
    return _engine


def retrieve_private(db, user, body):
    if not body.question.strip():
        raise HTTPException(422, 'Question required')
    with index_lock:
        docs = db.scalars(select(Document).where(Document.user_id == user.id, Document.status == 'indexed').order_by(Document.id)).all()
        rows, vectors = [], []
        try:
            for doc in docs:
                payload = json.loads(index_path(doc).read_text(encoding='utf-8'))
                if payload['sha256'] != doc.sha256 or len(payload['rows']) != len(payload['vectors']):
                    raise ValueError('Invalid index')
                if len(rows) + len(payload['rows']) > MAX_CHUNKS:
                    raise HTTPException(413, 'Corpus chunk limit exceeded')
                rows.extend({'content': r['content'], 'page': r['page'], 'document_id': doc.id, 'source': doc.original_filename} for r in payload['rows'])
                vectors.extend(payload['vectors'])
            results = get_engine().search(body.question, rows, vectors, body.top_k) if rows else []
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(503, 'Retrieval unavailable; reindex documents if necessary')
        return results


def retrieval_router(session, current_user):
    router = APIRouter(tags=['Retrieval'])
    @router.post('/documents/{document_id}/index')
    def build(document_id: int, user=Depends(current_user), db=Depends(session)):
        with index_lock:
            doc = db.scalar(select(Document).where(Document.id == document_id, Document.user_id == user.id))
            if doc is None:
                raise HTTPException(404, 'Document not found')
            target = index_path(doc)
            root = os.getenv('DOCUMENT_STORAGE_DIR')
            if not root or not Path(root).is_absolute():
                raise HTTPException(503, 'Private document storage not configured')
            path = Path(root) / str(user.id) / (doc.storage_key + '.pdf')
            temp = target.with_suffix('.' + uuid.uuid4().hex + '.tmp')
            doc.status = 'indexing'
            db.commit()
            try:
                if hashlib.sha256(path.read_bytes()).hexdigest() != doc.sha256:
                    raise ValueError('Document checksum mismatch')
                payload = get_engine().build(path, doc)
                payload['sha256'] = doc.sha256
                target.parent.mkdir(parents=True, exist_ok=True)
                temp.write_text(json.dumps(payload, allow_nan=False), encoding='utf-8')
                os.replace(temp, target)
                doc.status = 'indexed'
                db.commit()
            except Exception:
                db.rollback()
                temp.unlink(missing_ok=True)
                doc.status = 'failed'
                db.commit()
                raise HTTPException(422, 'Indexing failed; check document text and model availability')
            return {'document_id': doc.id, 'status': doc.status, 'chunks': len(payload['rows'])}

    @router.post('/retrieve')
    def retrieve(body: SearchInput, user=Depends(current_user), db=Depends(session)):
        return {'results': retrieve_private(db, user, body)}

    return router
