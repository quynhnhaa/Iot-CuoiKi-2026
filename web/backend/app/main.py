"""Backend quan ly me dem cho do an may dem va loai vien thuoc loi.

Backend nay chi quan ly du lieu nghiep vu va lich su. No khong gui lenh cho
dong co hay cam bien, va khong tu tinh lai logic ba nhan cua nhanh AI.
"""
import logging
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


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # Ban demo tao bang truc tiep. Khi schema on dinh thi chuyen sang Alembic.
    from app import db

    Base.metadata.create_all(db.engine)
    from app.schema_upgrade import ensure_added_columns

    for column in ensure_added_columns(db.engine):
        logging.getLogger('uvicorn.error').warning('Da them cot %s vao DB cu', column)
    if not get_settings().mfa_enabled:
        logging.getLogger('uvicorn.error').warning(
            'WEB_MFA_ENABLED=false: DA TAT xac thuc hai lop, chi dung khi chay thu'
        )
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
