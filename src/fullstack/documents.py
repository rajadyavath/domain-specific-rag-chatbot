import hashlib
import io
import os
import uuid
from datetime import datetime
from pathlib import Path
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict
from pypdf import PdfReader
from sqlalchemy import select
from .models import Document
from .retrieval import index_lock, remove_index

MAX_BYTES = 20 * 1024 * 1024

class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    original_filename: str
    size_bytes: int
    sha256: str
    page_count: int
    status: str
    created_at: datetime


def document_router(session, current_user):
    router = APIRouter(prefix='/documents', tags=['Documents'])

    def path_for(user_id, key):
        root = os.environ.get('DOCUMENT_STORAGE_DIR')
        if not root or not Path(root).is_absolute():
            raise HTTPException(503, 'Private document storage not configured')
        return Path(root) / str(user_id) / (key + '.pdf')

    def owned(db, user, document_id):
        doc = db.scalar(select(Document).where(Document.id == document_id, Document.user_id == user.id))
        if doc is None:
            raise HTTPException(404, 'Document not found')
        return doc

    @router.post('', response_model=DocumentResponse, status_code=201)
    def upload(file: UploadFile = File(...), user=Depends(current_user), db=Depends(session)):
        name = (file.filename or '').replace('\\', '/').rsplit('/', 1)[-1]
        if not name.lower().endswith('.pdf') or len(name) > 255 or any(ord(c)<32 for c in name):
            raise HTTPException(400, 'Invalid PDF filename')
        content = file.file.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise HTTPException(413, 'PDF exceeds 20 MB')
        if not content.startswith(b'%PDF-'):
            raise HTTPException(400, 'Invalid PDF')
        try:
            reader = PdfReader(io.BytesIO(content), strict=True)
            if reader.is_encrypted:
                raise ValueError('Encrypted PDF')
            pages = len(reader.pages)
            if not 1 <= pages <= 1000:
                raise ValueError('Invalid page count')
        except Exception:
            raise HTTPException(400, 'Invalid, encrypted or unsupported PDF')
        key = uuid.uuid4().hex
        path = path_for(user.id, key)
        doc = Document(user_id=user.id, original_filename=name, storage_key=key,
                       size_bytes=len(content), sha256=hashlib.sha256(content).hexdigest(),
                       page_count=pages, status='uploaded')
        created = False
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                created = True
                stream.write(content)
            db.add(doc)
            db.commit()
        except Exception:
            db.rollback()
            if created:
                path.unlink(missing_ok=True)
            raise
        db.refresh(doc)
        return doc

    @router.get('', response_model=list[DocumentResponse])
    def listing(user=Depends(current_user), db=Depends(session)):
        return db.scalars(select(Document).where(Document.user_id == user.id).order_by(Document.id.desc())).all()

    @router.get('/{document_id}', response_model=DocumentResponse)
    def detail(document_id: int, user=Depends(current_user), db=Depends(session)):
        return owned(db, user, document_id)

    @router.get('/{document_id}/download')
    def download(document_id: int, user=Depends(current_user), db=Depends(session)):
        doc = owned(db, user, document_id)
        path = path_for(user.id, doc.storage_key)
        if not path.is_file():
            raise HTTPException(404, 'Document file unavailable')
        return FileResponse(path, media_type='application/pdf', filename=doc.original_filename,
                            headers={'Cache-Control':'no-store', 'X-Content-Type-Options':'nosniff'})

    @router.delete('/{document_id}', status_code=204, response_class=Response)
    def delete(document_id: int, user=Depends(current_user), db=Depends(session)):
        with index_lock:
            doc = owned(db, user, document_id)
            path = path_for(user.id, doc.storage_key)
            # Remove authorization first; failed file cleanup leaves an inaccessible orphan.
            db.delete(doc)
            db.commit()
            path.unlink(missing_ok=True)
            remove_index(doc)
            return Response(status_code=204)

    return router
