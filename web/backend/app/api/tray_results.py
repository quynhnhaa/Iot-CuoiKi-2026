"""Nhan snapshot dem theo khay tu pipeline AI, va anh chot ket qua cua tung khay."""
import json
import os

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.batches import get_batch_or_404, queue_batch_telemetry
from app.api.deps import require_reader, require_recorder
from app.config import get_settings
from app.db import get_session
from app.models import BatchStatus, Target, TrayResult
from app.schemas.tray_result import TrayResultIn, TrayResultRead, clean_objects
from app.services import machine
from app.services.tray_verdict import summarize_counts, with_pill_verdicts

router = APIRouter(prefix='/batches/{batch_id}/tray-results', tags=['tray-results'])


def serialize(result: TrayResult) -> dict:
    return {
        'tray_number': result.tray_number,
        'counts': json.loads(result.counts_json),
        'image_path': result.image_path,
        'objects': json.loads(result.objects_json) if result.objects_json else None,
        'correct': result.correct,
        'wrong': result.wrong,
        'broken': result.broken,
        'created_at': result.created_at,
        'updated_at': result.updated_at,
    }


@router.get('', response_model=list[TrayResultRead], dependencies=[Depends(require_reader)])
def list_tray_results(batch_id: int, session: Session = Depends(get_session)) -> list[dict]:
    get_batch_or_404(batch_id, session)
    results = session.scalars(
        select(TrayResult)
        .where(TrayResult.batch_id == batch_id)
        .order_by(TrayResult.tray_number)
    )
    return [serialize(result) for result in results]


@router.put(
    '/{tray_number}', response_model=TrayResultRead, dependencies=[Depends(require_recorder)]
)
def replace_tray_result(
    batch_id: int,
    tray_number: int,
    payload: TrayResultIn,
    background_tasks: BackgroundTasks,
    session: Session = Depends(get_session),
) -> dict:
    """Luu toan bo ket qua moi nhat cua mot khay (1--2).

    PUT giup AI retry an toan: cung mot khay khong tao them dong va ket qua cu
    khong bi cong don vao giao dien.
    """
    if not 1 <= tray_number <= 2:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, 'So khay phai tu 1 den 2')
    batch = get_batch_or_404(batch_id, session)
    if BatchStatus(batch.status) is not BatchStatus.RUNNING:
        raise HTTPException(status.HTTP_409_CONFLICT, 'Me dem khong o trang thai running')

    result = session.scalar(
        select(TrayResult).where(
            TrayResult.batch_id == batch_id, TrayResult.tray_number == tray_number
        )
    )
    # Khay dau tien cua me: Pi da nap xong model va khoa suot me -> xac nhan phien ban that
    # (gia tri luc bat dau chi la tam). Cac khay sau / gui lai khong hoi Pi nua.
    first_tray = result is None and session.scalar(
        select(TrayResult.id).where(TrayResult.batch_id == batch_id).limit(1)) is None
    if first_tray and machine.is_enabled():
        batch.model_version = machine.running_model_version(loaded=True) or batch.model_version
    counts = [item.model_dump() for item in payload.counts]
    counts_json = json.dumps(counts, ensure_ascii=False)
    # Tinh ket luan mot lan o day roi luu: moi noi khac chi doc lai.
    target = session.get(Target, batch.target_id)
    summary = summarize_counts(counts, target)
    # Tung vien thuoc cung snapshot voi so luong: gui lai thi thay luon (khong gui = khong co).
    objects = with_pill_verdicts(clean_objects(payload.objects), target)
    objects_json = None if objects is None else json.dumps(objects, ensure_ascii=False)
    if result is None:
        result = TrayResult(
            batch_id=batch_id,
            tray_number=tray_number,
            counts_json=counts_json,
            image_path=payload.image_path,
            objects_json=objects_json,
            **summary,
        )
        session.add(result)
    else:
        result.counts_json = counts_json
        result.objects_json = objects_json
        result.correct, result.wrong, result.broken = summary['correct'], summary['wrong'], summary['broken']
        # Gui lai so luong khong kem anh thi giu anh da co (may gui so luong truoc, anh sau).
        if payload.image_path is not None:
            result.image_path = payload.image_path
    session.commit()
    session.refresh(result)
    # So vien cua me vua doi: gui telemetry (ThingsBoard tat thi khong lam gi).
    queue_batch_telemetry(background_tasks, batch, session)
    return serialize(result)


# Anh chot khay: may gui JPEG / PNG tho trong body. Chi nhan dung dinh dang da khai bao.
TRAY_IMAGE_TYPES = {
    'image/jpeg': ('.jpg', b'\xff\xd8\xff'),
    'image/png': ('.png', b'\x89PNG\r\n\x1a\n'),
}


# Me dang chay, hoac da xong (gui bo sung anh bi loi). Me cho chay / tam dung / huy: khong.
IMAGE_ALLOWED_STATUSES = {BatchStatus.RUNNING, BatchStatus.DONE}


def image_url(batch_id: int, tray_number: int) -> str:
    return f'/api/batches/{batch_id}/tray-results/{tray_number}/image'


def _tray_result_or_404(batch_id: int, tray_number: int, session: Session) -> TrayResult:
    result = session.scalar(
        select(TrayResult).where(
            TrayResult.batch_id == batch_id, TrayResult.tray_number == tray_number
        )
    )
    if result is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Khay nay chua co ket qua')
    return result


def _image_file(batch_id: int, tray_number: int):
    """Tim file anh da luu (bat ky duoi nao trong TRAY_IMAGE_TYPES)."""
    directory = get_settings().tray_images_dir / str(batch_id)
    for extension, _ in TRAY_IMAGE_TYPES.values():
        candidate = directory / f'tray{tray_number}{extension}'
        if candidate.is_file():
            return candidate
    return None


@router.put(
    '/{tray_number}/image', response_model=TrayResultRead, dependencies=[Depends(require_recorder)]
)
async def upload_tray_image(
    batch_id: int,
    tray_number: int,
    request: Request,
    session: Session = Depends(get_session),
) -> dict:
    """May gui anh chot ket qua cua mot khay, ngay sau khi gui so luong khay do.

    Body la file anh tho (Content-Type: image/jpeg hoac image/png). Gui lai thi
    anh moi thay anh cu. Phai gui so luong truoc: khay chua co ket qua -> 404.

    Nhan ca me da done: anh gui loi luc chay thi nut "Thu lai" gui bo sung sau khi
    me tu ket thuc. Anh chi la bang chung cho so luong da ghi, khong doi ket qua.
    Me da huy thi khong nhan.
    """
    if not 1 <= tray_number <= 2:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, 'So khay phai tu 1 den 2')
    content_type = (request.headers.get('content-type') or '').split(';')[0].strip().lower()
    specification = TRAY_IMAGE_TYPES.get(content_type)
    if specification is None:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, 'Chi nhan anh JPG hoac PNG')
    settings = get_settings()
    declared = request.headers.get('content-length')
    if declared and declared.isdigit() and int(declared) > settings.max_tray_image_bytes:
        raise HTTPException(413, 'Anh qua lon')
    content = await request.body()
    if len(content) > settings.max_tray_image_bytes:
        raise HTTPException(413, 'Anh qua lon')
    extension, signature = specification
    if not content.startswith(signature):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, 'Noi dung khong dung dinh dang anh da khai bao'
        )

    batch = get_batch_or_404(batch_id, session)
    if BatchStatus(batch.status) not in IMAGE_ALLOWED_STATUSES:
        raise HTTPException(status.HTTP_409_CONFLICT, 'Me dem khong nhan anh (chi me dang chay hoac da xong)')
    result = _tray_result_or_404(batch_id, tray_number, session)

    directory = settings.tray_images_dir / str(batch_id)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'tray{tray_number}{extension}'
    temporary = target.with_suffix(target.suffix + '.tmp')
    temporary.write_bytes(content)
    os.replace(temporary, target)
    # Doi tu JPG sang PNG (hoac nguoc lai) thi xoa file cu, tranh phuc vu nham anh cu.
    for other_extension, _ in TRAY_IMAGE_TYPES.values():
        if other_extension != extension:
            (directory / f'tray{tray_number}{other_extension}').unlink(missing_ok=True)

    result.image_path = image_url(batch_id, tray_number)
    session.commit()
    session.refresh(result)
    return serialize(result)


@router.get('/{tray_number}/image', dependencies=[Depends(require_reader)])
def get_tray_image(
    batch_id: int, tray_number: int, session: Session = Depends(get_session)
) -> FileResponse:
    get_batch_or_404(batch_id, session)
    _tray_result_or_404(batch_id, tray_number, session)
    path = _image_file(batch_id, tray_number)
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Khay nay chua co anh')
    return FileResponse(path, headers={'Cache-Control': 'private, no-cache'})
