import io
import hashlib
import pytest
from pypdf import PdfWriter
from sqlalchemy import select
from src.fullstack.models import Document
from src.fullstack.db import make_sessions
from test_conversations import setup

@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setenv('DOCUMENT_STORAGE_DIR', str(tmp_path))
    return tmp_path

def pdf():
    stream = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(stream)
    return stream.getvalue()

def upload(c, h, data=None, name='paper.pdf'):
    return c.post('/documents', headers=h, files={'file':(name, pdf() if data is None else data, 'application/pdf')})

def test_document_lifecycle(setup, storage):
    c, engine, a, b = setup
    data = pdf()
    r = upload(c, a, data, '../paper.pdf')
    assert r.status_code == 201, r.text
    doc = r.json()
    assert doc['status'] == 'uploaded' and doc['page_count'] == 1
    assert doc['sha256'] == hashlib.sha256(data).hexdigest()
    assert doc['original_filename'] == 'paper.pdf'
    assert 'storage_key' not in doc
    path = '/documents/'+str(doc['id'])
    assert c.get('/documents', headers=a).json() == [doc]
    assert c.get(path, headers=a).json() == doc
    assert c.get(path+'/download', headers=a).content == data
    assert c.get('/documents', headers=b).json() == []
    assert c.get(path, headers=b).status_code == 404
    assert c.get(path+'/download', headers=b).status_code == 404
    assert c.delete(path, headers=b).status_code == 404
    assert c.delete(path, headers=a).status_code == 204
    assert c.get(path, headers=a).status_code == 404
    assert not list(storage.rglob('*.pdf'))
    with make_sessions(engine)() as db:
        assert db.scalars(select(Document)).all() == []

def test_document_validation(setup, storage):
    c, _, a, _ = setup
    assert upload(c, {}, pdf()).status_code == 401
    assert c.get('/documents').status_code == 401
    assert upload(c, a, b'fake').status_code == 400
    assert upload(c, a, b'%PDF-1.7\ninvalid').status_code == 400
    assert upload(c, a, name='paper.txt').status_code == 400
    assert upload(c, a, b'x'*(20*1024*1024+1)).status_code == 413
    assert c.get('/documents', headers=a).json() == []
    assert not list(storage.rglob('*.pdf'))
