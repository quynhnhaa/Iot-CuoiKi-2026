"""API hang doi train model AI giua Web Server (admin) va May GPU Worker (X-API-Key)."""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import require_admin, require_machine
from app.api.model_releases import VERSION_RE, _parse_and_verify_bundle
from app.config import get_settings
from app.db import get_session
from app.models import (
    ModelRelease,
    ReleaseStatus,
    Target,
    TargetImage,
    TrainingJob,
    TrainingJobStatus,
    User,
)
from app.models.base import utcnow
from app.schemas.training_job import (
    TrainingDatasetTarget,
    TrainingJobClaimRead,
    TrainingJobCreate,
    TrainingJobFail,
    TrainingJobRead,
)

router = APIRouter(prefix='/training-jobs', tags=['training-jobs'])


def _to_job_read(job: TrainingJob) -> TrainingJobRead:
    return TrainingJobRead(
        id=job.id,
        target_version=job.target_version,
        status=TrainingJobStatus(job.status),
        note=job.note,
        release_id=job.release_id,
        log=job.log,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


@router.get('', response_model=list[TrainingJobRead], dependencies=[Depends(require_admin)])
def list_training_jobs(session: Session = Depends(get_session)) -> list[TrainingJobRead]:
    rows = session.scalars(select(TrainingJob).order_by(TrainingJob.id.desc())).all()
    return [_to_job_read(row) for row in rows]


@router.post('', response_model=TrainingJobRead, status_code=status.HTTP_201_CREATED)
def create_training_job(
    payload: TrainingJobCreate,
    admin: User = Depends(require_admin),
    session: Session = Depends(get_session),
) -> TrainingJobRead:
    version = payload.target_version.strip()
    if not VERSION_RE.match(version):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            'Phiên bản mục tiêu chỉ được chứa chữ, số, dấu chấm, gạch ngang, gạch dưới',
        )

    existing_release = session.scalar(select(ModelRelease).where(ModelRelease.version == version))
    if existing_release is not None:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Phiên bản model "{version}" đã tồn tại trong danh sách phát hành',
        )

    minimum = get_settings().min_target_images
    image_count = session.scalar(select(func.count(TargetImage.id))) or 0
    if image_count < minimum:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Cần có ít nhất {minimum} ảnh mẫu trước khi tạo yêu cầu train',
        )

    job = TrainingJob(
        target_version=version,
        status=TrainingJobStatus.PENDING,
        note=(payload.note or '').strip() or None,
        requested_by=admin.id,
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    return _to_job_read(job)


@router.post('/claim', response_model=TrainingJobClaimRead)
def claim_next_training_job(
    machine: User = Depends(require_machine),
    session: Session = Depends(get_session),
) -> TrainingJobClaimRead | Response:
    job = session.scalar(
        select(TrainingJob)
        .where(TrainingJob.status == TrainingJobStatus.PENDING)
        .order_by(TrainingJob.id.asc())
    )
    if job is None:
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    job.status = TrainingJobStatus.RUNNING
    job.worker_user_id = machine.id
    job.started_at = utcnow()
    session.commit()
    session.refresh(job)

    targets = session.scalars(select(Target).order_by(Target.id)).all()
    counts = dict(
        session.execute(
            select(TargetImage.target_id, func.count(TargetImage.id)).group_by(TargetImage.target_id)
        ).all()
    )
    dataset_targets = [
        TrainingDatasetTarget(
            id=target.id,
            code=target.code,
            name=target.name,
            recognition_label=target.recognition_label,
            image_count=int(counts.get(target.id, 0)),
        )
        for target in targets
        if counts.get(target.id, 0) > 0
    ]

    return TrainingJobClaimRead(
        id=job.id,
        target_version=job.target_version,
        note=job.note,
        dataset_url=f'/api/training-jobs/{job.id}/dataset.zip',
        complete_url=f'/api/training-jobs/{job.id}/complete',
        fail_url=f'/api/training-jobs/{job.id}/fail',
        targets=dataset_targets,
    )


@router.get('/{job_id}/dataset.zip', dependencies=[Depends(require_machine)])
def download_training_dataset(job_id: int, session: Session = Depends(get_session)) -> StreamingResponse:
    job = session.get(TrainingJob, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy yêu cầu train')

    settings = get_settings()
    targets = {target.id: target for target in session.scalars(select(Target)).all()}
    images = session.scalars(select(TargetImage).order_by(TargetImage.target_id, TargetImage.id)).all()

    buf = io.BytesIO()
    manifest_entries: list[dict] = []
    with zipfile.ZipFile(buf, mode='w', compression=zipfile.ZIP_DEFLATED) as archive:
        for img in images:
            target = targets.get(img.target_id)
            if target is None:
                continue
            disk_path = settings.target_images_dir / str(img.target_id) / img.stored_name
            if not disk_path.is_file():
                continue
            safe_code = re.sub(r'[^A-Za-z0-9._-]+', '_', target.code)
            arc_name = f'{safe_code}/{img.stored_name}'
            archive.write(disk_path, arcname=arc_name)
            manifest_entries.append(
                {
                    'target_id': target.id,
                    'target_code': target.code,
                    'target_name': target.name,
                    'recognition_label': target.recognition_label,
                    'file': arc_name,
                    'original_name': img.original_name,
                }
            )
        archive.writestr(
            'dataset_manifest.json',
            json.dumps(
                {'job_id': job.id, 'target_version': job.target_version, 'images': manifest_entries},
                ensure_ascii=False,
                indent=2,
            ),
        )

    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type='application/zip',
        headers={'Content-Disposition': f'attachment; filename="training-dataset-job-{job.id}.zip"'},
    )


@router.post('/{job_id}/complete', response_model=TrainingJobRead)
async def complete_training_job(
    job_id: int,
    file: UploadFile = File(),
    log: str | None = Form(default=None),
    machine: User = Depends(require_machine),
    session: Session = Depends(get_session),
) -> TrainingJobRead:
    job = session.get(TrainingJob, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy yêu cầu train')
    if TrainingJobStatus(job.status) is not TrainingJobStatus.RUNNING:
        raise HTTPException(status.HTTP_409_CONFLICT, 'Yêu cầu train không ở trạng thái đang chạy')

    settings = get_settings()
    content = await file.read(settings.max_model_bundle_bytes + 1)
    if len(content) > settings.max_model_bundle_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, 'Gói model vượt quá dung lượng cho phép')

    version, manifest, bundle_sha256 = _parse_and_verify_bundle(content)
    if version != job.target_version:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f'Phiên bản trong gói ({version}) không khớp phiên bản yêu cầu ({job.target_version})',
        )

    stored_name = f'model-v{version}-{uuid4().hex[:12]}.tar.gz'
    settings.model_releases_dir.mkdir(parents=True, exist_ok=True)
    destination = settings.model_releases_dir / stored_name
    destination.write_bytes(content)

    release = ModelRelease(
        version=version,
        status=ReleaseStatus.DRAFT,
        filename=Path(file.filename or f'pill-model-v{version}.tar.gz').name[:255],
        stored_name=stored_name,
        sha256=bundle_sha256,
        size_bytes=len(content),
        manifest_json=json.dumps(manifest, ensure_ascii=False),
        changelog=job.note or manifest.get('notes') or f'Tạo từ yêu cầu train #{job.id}',
        uploaded_by=machine.id,
    )
    session.add(release)
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Phiên bản model "{version}" đã tồn tại',
        ) from None

    job.release_id = release.id
    job.status = TrainingJobStatus.DONE
    job.log = (log or '').strip() or f'Đã tải lên gói v{version} (bản nháp)'
    job.finished_at = utcnow()
    session.commit()
    session.refresh(job)
    return _to_job_read(job)


@router.post('/{job_id}/fail', response_model=TrainingJobRead)
def fail_training_job(
    job_id: int,
    payload: TrainingJobFail,
    _: User = Depends(require_machine),
    session: Session = Depends(get_session),
) -> TrainingJobRead:
    job = session.get(TrainingJob, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy yêu cầu train')
    job.status = TrainingJobStatus.FAILED
    job.log = payload.log.strip()
    job.finished_at = utcnow()
    session.commit()
    session.refresh(job)
    return _to_job_read(job)
