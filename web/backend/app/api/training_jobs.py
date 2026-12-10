"""API hang doi train model AI giua Web Server (admin) va May GPU Worker (role trainer)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import case, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from app.api.deps import require_admin, require_trainer
from app.api.model_releases import (
    VERSION_RE,
    _get_published_release,
    _to_release_read,
    stream_and_verify_bundle,
)
from app.config import get_settings
from app.services.model_versions import version_reuse_reason
from app.db import get_session
from app.models import (
    ModelRelease,
    NotificationLevel,
    ReleaseStatus,
    Role,
    Target,
    TargetImage,
    TrainingJob,
    TrainingJobStatus,
    User,
)
from app.models.base import utcnow
from app.models.training_job import DEFAULT_TRAINING_RECOGNIZER, TrainingRecognizer
from app.schemas.training_job import (
    TrainingDatasetTarget,
    TrainingJobClaimRead,
    TrainingJobCreate,
    TrainingJobFail,
    TrainingJobRead,
    TrainingJobReleaseSummary,
    TrainingJobStatusRead,
    TrainingJobTarget,
)
from app.services.quality_gate import ACADEMIC_SCOPE_WARNING
from app.services.training_targets import (
    encode_target_ids,
    image_counts,
    job_target_ids,
    job_targets,
    parse_target_selection,
    target_label,
)

from app.services.notifications import notify

router = APIRouter(prefix='/training-jobs', tags=['training-jobs'])
LIST_LOG_PREVIEW_CHARS = 240


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def _job_recognizer(job: TrainingJob) -> TrainingRecognizer:
    # Job tao truoc migration 007 khong co gia tri -> dung model mac dinh cua goi Pi 4.
    # Gia tri la (sua tay, phien ban moi hon ghi) -> dung mac dinh, khong lam hong ca danh sach.
    try:
        return TrainingRecognizer(job.recognizer or DEFAULT_TRAINING_RECOGNIZER.value)
    except ValueError:
        return DEFAULT_TRAINING_RECOGNIZER


def _release_summaries(session: Session, jobs: list[TrainingJob]) -> dict[int, TrainingJobReleaseSummary]:
    ids = {job.release_id for job in jobs if job.release_id}
    if not ids:
        return {}
    published = _get_published_release(session)
    summaries: dict[int, TrainingJobReleaseSummary] = {}
    for release in session.scalars(select(ModelRelease).where(ModelRelease.id.in_(ids))).all():
        read = _to_release_read(release, published_release=published)
        gate, m = read.quality_gate, read.quality_gate.metrics
        summaries[release.id] = TrainingJobReleaseSummary(
            id=release.id,
            version=release.version,
            status=read.status.value,
            gate_status=gate.status,
            publishable=gate.publishable,
            warning_count=sum(1 for item in gate.warnings if item != ACADEMIC_SCOPE_WARNING),
            accuracy=m.accuracy,
            macro_f1=m.macro_f1,
            min_per_class_f1=m.min_per_class_f1,
            min_per_class_label=m.min_per_class_label,
            sample_count=m.sample_count,
        )
    return summaries


def _to_job_read(
    job: TrainingJob,
    *,
    truncate_log: bool = False,
    release: TrainingJobReleaseSummary | None = None,
    targets: list[TrainingJobTarget] | None = None,
    missing_target_count: int = 0,
    targets_unreadable: bool = False,
) -> TrainingJobRead:
    created = _as_utc(job.created_at)
    assert created is not None
    log_val = job.log
    is_truncated = False
    if truncate_log and log_val and len(log_val) > LIST_LOG_PREVIEW_CHARS:
        log_val = f'…{log_val[-LIST_LOG_PREVIEW_CHARS:]}'
        is_truncated = True
    return TrainingJobRead(
        id=job.id,
        target_version=job.target_version,
        status=TrainingJobStatus(job.status),
        note=job.note,
        recognizer=_job_recognizer(job),
        targets=targets,
        missing_target_count=missing_target_count,
        targets_unreadable=targets_unreadable,
        release_id=job.release_id,
        release=release,
        log=log_val,
        log_truncated=is_truncated,
        created_at=created,
        started_at=_as_utc(job.started_at),
        last_seen_at=_as_utc(job.last_seen_at),
        finished_at=_as_utc(job.finished_at),
    )


def _job_target_reads(session: Session, jobs: list[TrainingJob]) -> dict[int, dict]:
    """Loai thuoc da chon cua tung job, de dien vao TrainingJobRead. Mot truy van cho ca trang."""
    selections = {job.id: parse_target_selection(job) for job in jobs}
    wanted = {tid for ids, _bad in selections.values() if ids for tid in ids}
    found = (
        {t.id: t for t in session.scalars(select(Target).where(Target.id.in_(wanted))).all()}
        if wanted
        else {}
    )
    reads: dict[int, dict] = {}
    for job_id, (ids, unreadable) in selections.items():
        if ids is None:
            reads[job_id] = {'targets': None}
            continue
        reads[job_id] = {
            'targets': [
                TrainingJobTarget(id=tid, code=found[tid].code, label=target_label(found[tid]))
                for tid in ids
                if tid in found
            ],
            'missing_target_count': sum(1 for tid in ids if tid not in found),
            'targets_unreadable': unreadable,
        }
    return reads


def _read_job(session: Session, job: TrainingJob, **kwargs) -> TrainingJobRead:
    return _to_job_read(job, **_job_target_reads(session, [job])[job.id], **kwargs)


def _require_owned_running_job(session: Session, job_id: int, trainer: User) -> TrainingJob:
    """Chi cho phep dung worker da claim va khi job con dang RUNNING."""
    job = session.get(TrainingJob, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy yêu cầu train')
    if job.worker_user_id != trainer.id:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            'Yêu cầu train này không thuộc về máy GPU hiện tại',
        )
    if TrainingJobStatus(job.status) is not TrainingJobStatus.RUNNING:
        raise HTTPException(status.HTTP_409_CONFLICT, 'Yêu cầu train không ở trạng thái đang chạy')
    return job


def _required_job_target_labels(session: Session, job: TrainingJob) -> list[str]:
    """Nhan lop (recognition_label hoac code) cua cac loai thuoc job dua vao dataset."""
    labels: list[str] = []
    for target, _count in job_targets(session, job):
        label = target_label(target)
        if label and label not in labels:
            labels.append(label)
    return labels


@router.get('', response_model=list[TrainingJobRead], dependencies=[Depends(require_admin)])
def list_training_jobs(
    limit: int = Query(default=50, ge=1, le=200),
    before_id: int | None = Query(default=None, ge=1),
    session: Session = Depends(get_session),
) -> list[TrainingJobRead]:
    """Liet ke lich su job theo con tro `before_id` (giam dan theo id) va chi tra phan duoi ngan cua `log`."""
    stmt = select(TrainingJob)
    if before_id is not None:
        stmt = stmt.where(TrainingJob.id < before_id)
    rows = session.scalars(stmt.order_by(TrainingJob.id.desc()).limit(limit)).all()
    summaries = _release_summaries(session, list(rows))
    selections = _job_target_reads(session, list(rows))
    return [
        _to_job_read(
            row,
            truncate_log=True,
            release=summaries.get(row.release_id or 0),
            **selections[row.id],
        )
        for row in rows
    ]


@router.get('/{job_id}', response_model=TrainingJobRead, dependencies=[Depends(require_admin)])
def get_training_job(
    job_id: int,
    session: Session = Depends(get_session),
) -> TrainingJobRead:
    """Xem chi tiet 1 yeu cau train kem toan bo noi dung `log`."""
    job = session.get(TrainingJob, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy yêu cầu train')
    summaries = _release_summaries(session, [job])
    return _read_job(session, job, truncate_log=False, release=summaries.get(job.release_id or 0))


def _validate_selected_targets(session: Session, selected: list[int]) -> int:
    """Kiem tra danh sach loai thuoc nguoi dung chon; tra ve tong so anh mau cua chung.

    Code train dem lop theo nhan (recognition_label, trong thi ma), nen hai loai trung nhan
    chi la mot lop: dieu kien "it nhat 2" tinh tren nhan khac nhau.
    """
    if not selected:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, 'Chưa chọn loại thuốc nào để train')
    targets = {t.id: t for t in session.scalars(select(Target).where(Target.id.in_(selected))).all()}
    missing = [str(tid) for tid in selected if tid not in targets]
    if missing:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f'Không tìm thấy loại thuốc có id: {", ".join(missing)}. Hãy tải lại trang.',
        )
    counts = image_counts(session)
    no_images = [targets[tid].code for tid in selected if counts.get(tid, 0) == 0]
    if no_images:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f'Loại thuốc chưa có ảnh mẫu, không train được: {", ".join(no_images)}',
        )
    labels = {target_label(targets[tid]) for tid in selected}
    if len(labels) < 2:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            'Cần chọn ít nhất 2 loại thuốc có nhãn AI khác nhau để train nhận diện '
            f'(đang có {len(labels)} nhãn: {", ".join(sorted(labels))})',
        )
    return sum(counts[tid] for tid in selected)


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

    # Khong dung lai so phien ban da tung co (ke ca goi da xoa): OTA chi so so phien ban.
    reuse_reason = version_reuse_reason(session, version)
    if reuse_reason is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, reuse_reason)

    target_ids_json = None
    if payload.target_ids is None:
        image_count = session.scalar(select(func.count(TargetImage.id))) or 0
    else:
        selected = sorted(set(payload.target_ids))
        image_count = _validate_selected_targets(session, selected)
        target_ids_json = encode_target_ids(selected)

    minimum = get_settings().min_target_images
    if image_count < minimum:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Cần có ít nhất {minimum} ảnh mẫu trước khi tạo yêu cầu train',
        )

    job = TrainingJob(
        target_version=version,
        status=TrainingJobStatus.PENDING,
        note=(payload.note or '').strip() or None,
        recognizer=payload.recognizer.value,
        target_ids_json=target_ids_json,
        requested_by=admin.id,
    )
    session.add(job)
    notify(
        session,
        kind='training.requested',
        title='Đã tạo yêu cầu train',
        message=f'{admin.username} yêu cầu train phiên bản {version}. Máy GPU sẽ tự nhận việc.',
        link='/targets',
        audience_role=Role.ADMIN,
        actor_id=admin.id,
    )
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Đang có yêu cầu train chưa hoàn tất cho phiên bản "{version}"',
        ) from None
    session.refresh(job)
    return _read_job(session, job)


@router.post('/{job_id}/cancel', response_model=TrainingJobRead)
def cancel_training_job(
    job_id: int,
    admin: User = Depends(require_admin),
    session: Session = Depends(get_session),
) -> TrainingJobRead:
    """Cho phep admin huy job PENDING hoac RUNNING (worker poll /status se dung ngay cay tien trinh GPU)."""
    result = session.execute(
        update(TrainingJob)
        .where(
            TrainingJob.id == job_id,
            TrainingJob.status.in_((TrainingJobStatus.PENDING, TrainingJobStatus.RUNNING)),
        )
        .values(
            status=TrainingJobStatus.CANCELLED,
            log=case(
                (TrainingJob.log.is_(None), 'Đã hủy bởi quản trị viên'),
                (TrainingJob.log == '', 'Đã hủy bởi quản trị viên'),
                else_=TrainingJob.log + '\n[Đã hủy bởi quản trị viên]',
            ),
            finished_at=utcnow(),
        )
    )
    if result.rowcount != 1:
        session.rollback()
        existing = session.get(TrainingJob, job_id)
        if existing is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy yêu cầu train')
        raise HTTPException(status.HTTP_409_CONFLICT, 'Yêu cầu train đã kết thúc, không thể hủy')
    job = session.get(TrainingJob, job_id)
    assert job is not None
    notify(
        session,
        kind='training.cancelled',
        level=NotificationLevel.WARNING,
        title='Yêu cầu train đã bị hủy',
        message=f'{admin.username} đã hủy yêu cầu train #{job.id} (v{job.target_version}).',
        link='/targets',
        audience_role=Role.ADMIN,
        actor_id=admin.id,
    )
    session.commit()
    return _read_job(session, job)


def _selection_problem(session: Session, job: TrainingJob) -> str | None:
    """Ly do job co danh sach thuoc khong train duoc nua (duoi 2 nhan con anh), hoac None.

    Job cu (moi loai) giu nguyen nhu truoc: worker tu bao loi neu thieu lop.
    """
    selected = job_target_ids(job)
    if selected is None:
        return None
    usable = job_targets(session, job)
    labels = {target_label(target) for target, _count in usable}
    if len(labels) >= 2:
        return None
    usable_ids = {target.id for target, _count in usable}
    lost_ids = [tid for tid in selected if tid not in usable_ids]
    codes = {t.id: t.code for t in session.scalars(select(Target).where(Target.id.in_(lost_ids))).all()}
    lost = ', '.join(codes.get(tid, f'#{tid} (đã xoá)') for tid in lost_ids) or 'không có'
    return (
        f'Cần ít nhất 2 loại thuốc có nhãn AI khác nhau còn ảnh mẫu, hiện còn {len(labels)}. '
        f'Loại đã chọn nhưng không còn ảnh hoặc đã bị xoá: {lost}. Hãy tạo lại yêu cầu train.'
    )


@router.post('/claim', response_model=TrainingJobClaimRead)
def claim_next_training_job(
    trainer: User = Depends(require_trainer),
    session: Session = Depends(get_session),
) -> TrainingJobClaimRead | Response:
    """Nhan job pending bang UPDATE co dieu kien de chong 2 worker lay trung 1 job."""
    claimed_job: TrainingJob | None = None
    candidate_ids = session.scalars(
        select(TrainingJob.id)
        .where(TrainingJob.status == TrainingJobStatus.PENDING)
        .order_by(TrainingJob.id.asc())
        .limit(10)
    ).all()

    for candidate_id in candidate_ids:
        now = utcnow()
        result = session.execute(
            update(TrainingJob)
            .where(
                TrainingJob.id == candidate_id,
                TrainingJob.status == TrainingJobStatus.PENDING,
            )
            .values(
                status=TrainingJobStatus.RUNNING,
                worker_user_id=trainer.id,
                started_at=now,
                last_seen_at=now,
            )
        )
        if result.rowcount == 1:
            claimed_job = session.get(TrainingJob, candidate_id)
            assert claimed_job is not None
            problem = _selection_problem(session, claimed_job)
            if problem is not None:
                # Danh sach thuoc khong con du de train (loai mat anh / bi xoa sau khi tao):
                # bao loi ngay thay vi de may GPU tai dataset roi moi that bai.
                claimed_job.status = TrainingJobStatus.FAILED
                claimed_job.log = problem
                claimed_job.finished_at = now
                notify(
                    session,
                    kind='training.failed',
                    level=NotificationLevel.ERROR,
                    title='Train thất bại',
                    message=f'Yêu cầu train #{claimed_job.id} (v{claimed_job.target_version}): {problem}',
                    link='/targets',
                    audience_role=Role.ADMIN,
                    actor_id=trainer.id,
                )
                session.commit()
                claimed_job = None
                continue
            # Bao rieng cho nguoi da yeu cau: viec cua ho da co may nhan.
            if claimed_job.requested_by is not None:
                notify(
                    session,
                    kind='training.started',
                    title='Máy GPU đã bắt đầu train',
                    message=(
                        f'Yêu cầu train #{claimed_job.id} (v{claimed_job.target_version}) '
                        f'đang chạy trên máy {trainer.username}.'
                    ),
                    link='/targets',
                    recipient_id=claimed_job.requested_by,
                    actor_id=trainer.id,
                )
            session.commit()
            break
        session.commit()

    if claimed_job is None:
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    dataset_targets = [
        TrainingDatasetTarget(
            id=target.id,
            code=target.code,
            name=target.name,
            recognition_label=target.recognition_label,
            image_count=count,
        )
        for target, count in job_targets(session, claimed_job)
    ]

    return TrainingJobClaimRead(
        id=claimed_job.id,
        target_version=claimed_job.target_version,
        note=claimed_job.note,
        recognizer=_job_recognizer(claimed_job),
        dataset_url=f'/api/training-jobs/{claimed_job.id}/dataset.zip',
        status_url=f'/api/training-jobs/{claimed_job.id}/status',
        complete_url=f'/api/training-jobs/{claimed_job.id}/complete',
        fail_url=f'/api/training-jobs/{claimed_job.id}/fail',
        targets=dataset_targets,
    )


@router.get('/{job_id}/status', response_model=TrainingJobStatusRead)
def get_training_job_status(
    job_id: int,
    trainer: User = Depends(require_trainer),
    session: Session = Depends(get_session),
) -> TrainingJobStatusRead:
    """Cho phep worker da claim kiem tra trang thai job va cap nhat nhip tim last_seen_at."""
    job = session.get(TrainingJob, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy yêu cầu train')
    if job.worker_user_id != trainer.id:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            'Yêu cầu train này không thuộc về máy GPU hiện tại',
        )
    current_status = TrainingJobStatus(job.status)
    if current_status is TrainingJobStatus.RUNNING:
        job.last_seen_at = utcnow()
        session.commit()
    return TrainingJobStatusRead(id=job.id, status=current_status)


@router.get('/{job_id}/dataset.zip')
def download_training_dataset(
    job_id: int,
    trainer: User = Depends(require_trainer),
    session: Session = Depends(get_session),
) -> FileResponse:
    job = _require_owned_running_job(session, job_id, trainer)
    job.last_seen_at = utcnow()
    session.commit()

    settings = get_settings()
    targets = {target.id: target for target, _count in job_targets(session, job)}
    images_stmt = (
        select(TargetImage)
        .where(TargetImage.target_id.in_(list(targets)))
        .order_by(TargetImage.target_id, TargetImage.id)
    )
    if job.started_at is not None:
        images_stmt = images_stmt.where(TargetImage.created_at <= job.started_at)
    images = session.scalars(images_stmt).all()

    tmp_handle = tempfile.NamedTemporaryFile(prefix=f'dataset-job-{job.id}-', suffix='.zip', delete=False)
    tmp_path = Path(tmp_handle.name)
    tmp_handle.close()

    manifest_entries: list[dict] = []
    try:
        with zipfile.ZipFile(tmp_path, mode='w', compression=zipfile.ZIP_DEFLATED) as archive:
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
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return FileResponse(
        path=tmp_path,
        media_type='application/zip',
        filename=f'training-dataset-job-{job.id}.zip',
        background=BackgroundTask(tmp_path.unlink, missing_ok=True),
    )


@router.post('/{job_id}/complete', response_model=TrainingJobRead)
async def complete_training_job(
    job_id: int,
    file: UploadFile = File(),
    log: str | None = Form(default=None),
    trainer: User = Depends(require_trainer),
    session: Session = Depends(get_session),
) -> TrainingJobRead:
    job = _require_owned_running_job(session, job_id, trainer)

    settings = get_settings()
    version, manifest, bundle_sha256, size_bytes, tmp_path = await stream_and_verify_bundle(
        file,
        settings.model_releases_dir,
        settings.max_model_bundle_bytes,
    )
    if version != job.target_version:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f'Phiên bản trong gói ({version}) không khớp phiên bản yêu cầu ({job.target_version})',
        )

    required_labels = _required_job_target_labels(session, job)
    raw_supported = manifest.get('supported_targets')
    supported_set = (
        {str(item).strip() for item in raw_supported if str(item).strip()}
        if isinstance(raw_supported, list)
        else set()
    )
    missing_labels = [lbl for lbl in required_labels if lbl not in supported_set]
    if missing_labels:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f'Gói model thiếu nhãn mục tiêu của yêu cầu train: {", ".join(missing_labels)}',
        )

    stored_name = f'model-v{version}-{uuid4().hex[:12]}.tar.gz'
    destination = settings.model_releases_dir / stored_name
    os.replace(tmp_path, destination)

    try:
        release = ModelRelease(
            version=version,
            status=ReleaseStatus.DRAFT,
            filename=Path(file.filename or f'pill-model-v{version}.tar.gz').name[:255],
            stored_name=stored_name,
            sha256=bundle_sha256,
            size_bytes=size_bytes,
            manifest_json=json.dumps(manifest, ensure_ascii=False),
            # Khong lay manifest.notes: job khong co ghi chu thi worker nhet ca nhat ky train vao do
            # (nhat ky da xem duoc o nut "Xem nhat ky" cua job).
            changelog=(job.note or '').strip() or f'Tạo từ yêu cầu train #{job.id}',
            uploaded_by=trainer.id,
        )
        session.add(release)
        session.flush()

        result = session.execute(
            update(TrainingJob)
            .where(
                TrainingJob.id == job_id,
                TrainingJob.worker_user_id == trainer.id,
                TrainingJob.status == TrainingJobStatus.RUNNING,
            )
            .values(
                release_id=release.id,
                status=TrainingJobStatus.DONE,
                log=(log or '').strip() or f'Đã tải lên gói v{version} (bản nháp)',
                finished_at=utcnow(),
            )
        )
        if result.rowcount != 1:
            session.rollback()
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                'Yêu cầu train không còn ở trạng thái đang chạy',
            )
        notify(
            session,
            kind='training.completed',
            level=NotificationLevel.SUCCESS,
            title='Train xong, có bản nháp mới',
            message=(
                f'Yêu cầu train #{job_id} đã xong. Phiên bản {version} đang ở dạng bản nháp, '
                'chờ quản trị viên xuất bản.'
            ),
            link='/model-releases',
            audience_role=Role.ADMIN,
            actor_id=trainer.id,
        )
        session.commit()
    except IntegrityError:
        session.rollback()
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Phiên bản model "{version}" đã tồn tại',
        ) from None
    except HTTPException:
        raise
    except Exception:
        session.rollback()
        destination.unlink(missing_ok=True)
        raise

    session.expire_all()
    updated_job = session.get(TrainingJob, job_id)
    assert updated_job is not None
    return _read_job(session, updated_job)


@router.post('/{job_id}/fail', response_model=TrainingJobRead)
def fail_training_job(
    job_id: int,
    payload: TrainingJobFail,
    trainer: User = Depends(require_trainer),
    session: Session = Depends(get_session),
) -> TrainingJobRead:
    result = session.execute(
        update(TrainingJob)
        .where(
            TrainingJob.id == job_id,
            TrainingJob.worker_user_id == trainer.id,
            TrainingJob.status == TrainingJobStatus.RUNNING,
        )
        .values(
            status=TrainingJobStatus.FAILED,
            log=payload.log.strip(),
            finished_at=utcnow(),
        )
    )
    if result.rowcount != 1:
        session.rollback()
        _require_owned_running_job(session, job_id, trainer)
        raise HTTPException(status.HTTP_409_CONFLICT, 'Yêu cầu train không còn ở trạng thái đang chạy')
    notify(
        session,
        kind='training.failed',
        level=NotificationLevel.ERROR,
        title='Train thất bại',
        message=f'Yêu cầu train #{job_id} thất bại trên máy {trainer.username}. Mở yêu cầu để xem log.',
        link='/targets',
        audience_role=Role.ADMIN,
        actor_id=trainer.id,
    )
    session.commit()
    session.expire_all()
    updated_job = session.get(TrainingJob, job_id)
    assert updated_job is not None
    return _read_job(session, updated_job)
