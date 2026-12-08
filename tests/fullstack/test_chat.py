import time
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.pool import StaticPool
from src.fullstack.db import Base, make_sessions
from src.fullstack.models import Message
from src.fullstack.main import create_app
from src.fullstack.inference import Generation
from src.fullstack import chat


class TestProvider:
    __test__ = False
    name = 'test-only'
    modes = ('base', 'finetuned')
    def generate(self, question, evidence, mode):
        return Generation('Test fixture answer', (0,))


@pytest.fixture
def setup(monkeypatch):
    engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    @event.listens_for(engine, 'connect')
    def fk(conn, _):
        conn.execute('PRAGMA foreign_keys=ON')
    Base.metadata.create_all(engine)
    monkeypatch.setattr(chat, 'retrieve_private', lambda db, user, body: [{'content': 'private evidence', 'document_id': user.id, 'page': 1}])
    def run(provider=None, timeout=60):
        return TestClient(create_app(engine, 'x'*48, provider, timeout))
    yield run, engine
    engine.dispose()


def accounts(c):
    headers = []
    for email in ('alice@example.com', 'bob@example.com'):
        data = {'email': email, 'password': 'safe-test-password-123'}
        assert c.post('/auth/register', json=data).status_code == 201
        headers.append({'Authorization': 'Bearer '+c.post('/auth/login', json=data).json()['access_token']})
    a,b = headers
    cid = c.post('/conversations', headers=a, json={'title':'Research'}).json()['id']
    return a,b,f'/conversations/{cid}'


Q = {'question':'battery health'}


def test_unconfigured(setup):
    run, _ = setup
    with run() as c:
        a,b,path = accounts(c)
        assert c.get('/inference/health', headers=a).json() == {'status':'unavailable','provider':'not_configured'}
        assert c.post(path+'/messages', headers=a, json=Q).status_code == 503
        assert c.get(path, headers=a).json()['messages'] == []


def test_success_and_ownership(setup):
    run, _ = setup
    with run(TestProvider()) as c:
        a,b,path = accounts(c)
        assert c.post(path+'/messages', json=Q).status_code == 401
        assert c.post(path+'/messages', headers=b, json=Q).status_code == 404
        for mode in ('base','finetuned'):
            r = c.post(path+'/messages', headers=a, json={**Q,'mode':mode})
            assert r.status_code == 201, r.text
            assert r.json()['assistant_message']['model_mode'] == mode
            assert r.json()['assistant_message']['sources'][0]['document_id'] == 1
        assert [m['role'] for m in c.get(path, headers=a).json()['messages']] == ['user','assistant']*2
        for bad in ({'mode':'invalid'}, {'question':'   '}, {'top_k':21}):
            assert c.post(path+'/messages', headers=a, json={**Q,**bad}).status_code == 422


@pytest.mark.parametrize('failure,expected', [('error',503),('timeout',504),('invalid',503)])
def test_failure_atomic(setup, failure, expected):
    run, engine = setup
    class Broken(TestProvider):
        def generate(self, *args):
            if failure == 'error': raise RuntimeError('private error')
            if failure == 'timeout': time.sleep(.1)
            return Generation('bad', (99,))
    with run(Broken(), .01) as c:
        a,b,path = accounts(c)
        assert c.post(path+'/messages', headers=a, json=Q).status_code == expected
        with make_sessions(engine)() as db:
            assert db.scalars(select(Message)).all() == []
