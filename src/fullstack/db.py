import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

load_dotenv(Path(__file__).resolve().parents[2] / '.env.fullstack')

class Base(DeclarativeBase):
    pass

def database_url():
    url = os.environ.get('DATABASE_URL')
    if not url:
        raise RuntimeError('DATABASE_URL is required')
    return url

def make_engine(url=None):
    return create_engine(url or database_url(), pool_pre_ping=True, hide_parameters=True)

def make_sessions(engine):
    return sessionmaker(bind=engine, expire_on_commit=False)
