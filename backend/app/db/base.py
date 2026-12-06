"""SQLAlchemy 2.0 declarative base and cross-dialect column type helpers."""

from sqlalchemy import JSON, String
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""


JSONType = JSON().with_variant(postgresql.JSONB(astext_type=None), "postgresql")
StringArrayType = JSON().with_variant(postgresql.ARRAY(String(128)), "postgresql")
