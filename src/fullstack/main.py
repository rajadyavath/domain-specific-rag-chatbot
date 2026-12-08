import os
from contextlib import asynccontextmanager
from datetime import datetime
import jwt
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr, Field, ConfigDict
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from .db import make_engine, make_sessions
from .models import User
from .conversations import conversation_router
from .documents import document_router
from .retrieval import retrieval_router
from .chat import chat_router
from .inference import InferenceService
from .security import hash_password, verify_password, issue_token, read_token

class Credentials(BaseModel):
    email: EmailStr = Field(max_length=254)
    password: str = Field(min_length=12, max_length=128)

class LoginCredentials(BaseModel):
    email: EmailStr = Field(max_length=254)
    password: str = Field(min_length=1, max_length=128)

class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: EmailStr
    created_at: datetime

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = 'bearer'

bearer = HTTPBearer(auto_error=False)

def create_app(engine=None, secret=None, provider=None, inference_timeout=60):
    inference = InferenceService(provider, inference_timeout)
    @asynccontextmanager
    async def lifespan(app):
        key = secret or os.environ.get('JWT_SECRET', '')
        if len(key.encode()) < 32:
            raise RuntimeError('JWT_SECRET must contain at least 32 bytes')
        db_engine = engine if engine is not None else make_engine()
        app.state.sessions = make_sessions(db_engine)
        app.state.secret = key
        app.state.dummy_hash = hash_password('not-a-real-account-password')
        try:
            yield
        finally:
            inference.close()
            if engine is None:
                db_engine.dispose()

    app = FastAPI(title='Scientific RAG — Account API', lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173','http://127.0.0.1:5173'],
                       allow_methods=['GET','POST','PATCH','DELETE'], allow_headers=['Authorization','Content-Type'])

    def session():
        with app.state.sessions() as db:
            yield db

    def unauthorized():
        return HTTPException(401, 'Invalid credentials or token', headers={'WWW-Authenticate':'Bearer'})

    def current_user(auth: HTTPAuthorizationCredentials | None = Depends(bearer), db=Depends(session)):
        if auth is None:
            raise unauthorized()
        try:
            user_id = read_token(auth.credentials, app.state.secret)
        except (jwt.PyJWTError, ValueError, TypeError):
            raise unauthorized()
        user = db.get(User, user_id)
        if user is None:
            raise unauthorized()
        return user

    @app.get('/health')
    def health(db=Depends(session)):
        try:
            db.execute(text('SELECT 1'))
            db.execute(select(User.id).limit(1))
        except SQLAlchemyError:
            raise HTTPException(503, 'Database or schema unavailable')
        return {'status':'healthy','database':'connected'}

    @app.post('/auth/register', response_model=UserResponse, status_code=201)
    def register(body: Credentials, db=Depends(session)):
        user = User(email=str(body.email).lower(), password_hash=hash_password(body.password))
        db.add(user)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(409, 'Account already exists')
        db.refresh(user)
        return user

    @app.post('/auth/login', response_model=TokenResponse)
    def login(body: LoginCredentials, db=Depends(session)):
        user = db.scalar(select(User).where(User.email == str(body.email).lower()))
        valid = verify_password(user.password_hash if user else app.state.dummy_hash, body.password)
        if not user or not valid:
            raise unauthorized()
        return TokenResponse(access_token=issue_token(user.id, app.state.secret))

    @app.get('/auth/me', response_model=UserResponse)
    def me(user=Depends(current_user)):
        return user

    app.include_router(conversation_router(session, current_user))
    app.include_router(document_router(session, current_user))
    app.include_router(retrieval_router(session, current_user))
    app.include_router(chat_router(session, current_user, inference))
    return app

app = create_app()
