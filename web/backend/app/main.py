"""Backend quan ly me dem cho do an may dem va loai vien thuoc loi.

Backend nay chi quan ly du lieu nghiep vu va lich su. No khong gui lenh cho
dong co hay cam bien, va khong tu tinh lai logic ba nhan cua nhanh AI.
"""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware

from app.api import api_router
from app.api.validation import validation_error_handler
from app.config import get_settings
from app.models import Base

settings = get_settings()


def ensure_schema_upgrades(target_engine) -> None:
    """Bo sung cot moi an toan cho CSDL SQLite/PostgreSQL da tao tu phien ban truoc."""
    from sqlalchemy import inspect, text

    inspector = inspect(target_engine)
    if inspector.has_table('training_jobs'):
        existing_cols = {col['name'] for col in inspector.get_columns('training_jobs')}
        if 'last_seen_at' not in existing_cols:
            with target_engine.begin() as conn:
                conn.execute(text('ALTER TABLE training_jobs ADD COLUMN last_seen_at TIMESTAMP'))


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # Ban demo tao bang truc tiep. Khi schema on dinh thi chuyen sang Alembic.
    from app import db

    Base.metadata.create_all(db.engine)
    ensure_schema_upgrades(db.engine)
    yield


app = FastAPI(title=settings.app_name, version='0.1.0', lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)
app.include_router(api_router)

# Loi kiem tra truong cua pydantic khong di qua HTTPException, nen phai bat
# rieng; xem app/api/validation.py.
app.add_exception_handler(RequestValidationError, validation_error_handler)


@app.get('/')
def root() -> dict:
    return {'app': settings.app_name, 'docs': '/docs', 'api': '/api/health'}
