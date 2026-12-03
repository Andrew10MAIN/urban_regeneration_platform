from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

# Credentials come from the environment: docker compose sets DATABASE_URL in
# the containers, on the host src.config.env reads it from .env. There is no
# hard-coded fallback — a default password in the repository is a leak.
from src.config.env import database_url

DATABASE_URL = database_url()

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
Session = sessionmaker(bind=engine)


def get_engine():
    return engine


def get_connection():
    """Context manager — use with `with get_connection() as conn:`"""
    return engine.connect()


def query(sql: str, **params):
    """Quick helper for raw SQL queries, returns list of dicts."""
    with engine.connect() as conn:
        result = conn.execute(text(sql), params)
        return [dict(row._mapping) for row in result]
