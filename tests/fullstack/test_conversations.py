import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.pool import StaticPool
from fastapi.testclient import TestClient
from src.fullstack.db import Base, make_sessions
from src.fullstack.models import Message
from src.fullstack.main import create_app


@pytest.fixture
def setup():
    engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    @event.listens_for(engine, 'connect')
    def enable_fk(conn, _):
        conn.execute('PRAGMA foreign_keys=ON')
    Base.metadata.create_all(engine)
    with TestClient(create_app(engine, 'x'*48)) as c:
        headers = []
        for email in ['alice@example.com', 'bob@example.com']:
            data = {'email': email, 'password': 'safe-test-password-123'}
            assert c.post('/auth/register', json=data).status_code == 201
            token = c.post('/auth/login', json=data).json()['access_token']
            headers.append({'Authorization': 'Bearer '+token})
        yield c, engine, *headers
    engine.dispose()


def create(c, h):
    r = c.post('/conversations', json={'title':'  Research  '}, headers=h)
    assert r.status_code == 201, r.text
    assert r.json()['title'] == 'Research'
    return r.json()['id']


def test_crud_and_history(setup):
    c, engine, a, _ = setup
    cid = create(c, a)
    path = f'/conversations/{cid}'
    assert c.get('/conversations', headers=a).json()[0]['id'] == cid
    assert c.get(path, headers=a).json()['messages'] == []
    with make_sessions(engine)() as db:
        db.add(Message(conversation_id=cid, role='user', content='Test question'))
        db.commit()
    assert c.get(path, headers=a).json()['messages'][0]['content'] == 'Test question'
    assert c.patch(path, headers=a, json={'title':'Renamed'}).json()['title'] == 'Renamed'
    assert c.delete(path, headers=a).status_code == 204
    assert c.get(path, headers=a).status_code == 404
    with make_sessions(engine)() as db:
        assert db.scalars(select(Message)).all() == []


def test_ownership(setup):
    c, _, a, b = setup
    cid = create(c, a)
    path = f'/conversations/{cid}'
    assert c.get('/conversations', headers=b).json() == []
    assert c.get(path, headers=b).status_code == 404
    assert c.patch(path, headers=b, json={'title':'Other'}).status_code == 404
    assert c.delete(path, headers=b).status_code == 404
    assert c.get(path, headers=a).json()['title'] == 'Research'


def test_auth_and_validation(setup):
    c, _, a, _ = setup
    cid = create(c, a)
    path = f'/conversations/{cid}'
    assert c.get('/conversations').status_code == 401
    assert c.post('/conversations', json={'title':'Test'}).status_code == 401
    assert c.get(path).status_code == 401
    assert c.patch(path, json={'title':'Test'}).status_code == 401
    assert c.delete(path).status_code == 401
    for title in ['', '   ', 'x'*201]:
        assert c.post('/conversations', headers=a, json={'title':title}).status_code == 422
        assert c.patch(path, headers=a, json={'title':title}).status_code == 422
    assert c.options(path, headers={'Origin':'http://localhost:5173','Access-Control-Request-Method':'PATCH'}).status_code == 200
    assert c.options(path, headers={'Origin':'http://localhost:5173','Access-Control-Request-Method':'DELETE'}).status_code == 200
