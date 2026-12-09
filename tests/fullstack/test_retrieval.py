from test_documents import setup, storage, upload
from src.fullstack import retrieval


def test_private_retrieval(setup, storage, monkeypatch, tmp_path):
    c, _, a, b = setup
    monkeypatch.setenv('INDEX_STORAGE_DIR', str(tmp_path / 'indexes'))
    class FakeEngine:
        def build(self, path, doc):
            return {'rows': [{'content': doc.original_filename, 'page': 1}], 'vectors': [[1.0]*384]}
        def search(self, question, rows, vectors, top_k):
            return rows[:top_k]
    monkeypatch.setattr(retrieval, 'RetrievalEngine', FakeEngine)
    x = upload(c, a, name='alice.pdf').json()['id']
    y = upload(c, b, name='bob.pdf').json()['id']
    path = f'/documents/{x}/index'
    assert c.post(path, headers=b).status_code == 404
    assert c.post(path).status_code == 401
    assert c.post(path, headers=a).status_code == 200
    assert c.post(f'/documents/{y}/index', headers=b).status_code == 200
    q = {'question':'battery health'}
    assert c.post('/retrieve', json=q).status_code == 401
    assert [r['document_id'] for r in c.post('/retrieve', headers=a, json=q).json()['results']] == [x]
    assert [r['document_id'] for r in c.post('/retrieve', headers=b, json=q).json()['results']] == [y]
    assert c.delete(f'/documents/{x}', headers=a).status_code == 204
    assert c.post('/retrieve', headers=a, json=q).json()['results'] == []
    assert len(list((tmp_path/'indexes').rglob('*.json'))) == 1
