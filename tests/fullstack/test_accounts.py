import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.pool import StaticPool
from fastapi.testclient import TestClient
from src.fullstack.db import Base, make_sessions
from src.fullstack.models import User
from src.fullstack.main import create_app

@pytest.fixture
def client():
    engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with TestClient(create_app(engine, 'x'*48)) as c:
        yield c, engine
    engine.dispose()

DATA = {'email':'test@example.com','password':'safe-test-password-123'}

def test_registration_and_login(client):
    c, engine = client
    assert c.get('/health').status_code == 200
    r = c.post('/auth/register',json=DATA)
    assert r.status_code == 201, r.text
    assert 'password_hash' not in r.json()
    with make_sessions(engine)() as db:
        user = db.scalar(select(User))
        assert user.password_hash.startswith('$argon2id$') and user.password_hash != DATA['password']
    token = c.post('/auth/login',json=DATA).json()['access_token']
    assert c.get('/auth/me',headers={'Authorization':'Bearer '+token}).json()['email'] == DATA['email']

def test_duplicate_and_validation(client):
    c, _ = client
    assert c.post('/auth/register',json=DATA).status_code == 201
    assert c.post('/auth/register',json={**DATA,'email':'TEST@example.com'}).status_code == 409
    assert c.post('/auth/register',json={**DATA,'password':'short'}).status_code == 422

def test_invalid_credentials_and_token(client):
    c, _ = client
    assert c.post('/auth/register',json=DATA).status_code == 201
    assert c.post('/auth/login',json={**DATA,'password':'incorrect'}).status_code == 401
    assert c.post('/auth/login',json={**DATA,'email':'unknown@example.com'}).status_code == 401
    assert c.get('/auth/me').status_code == 401
    assert c.get('/auth/me',headers={'Authorization':'Bearer bad'}).status_code == 401
