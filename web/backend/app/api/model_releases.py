"""API phat hanh OTA model AI: admin upload/xuat ban, Raspberry Pi tu tai va bao cao."""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import hashlib
import json
import logging
import os
import re
import tarfile
import tempfile
import zlib
from pathlib import Path, PurePosixPath
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api.deps import require_admin, require_machine
from app.config import get_settings
from app.db import get_session
from app.models import (
    DeviceOtaState,
    DeviceOtaStatus,
    ModelRelease,
    NotificationLevel,
    ReleaseStatus,
    Role,
    TrainingJob,
    User,
)
from app.models.base import utcnow
from app.schemas.model_release import (
    DeviceLatestModelRead,
    DeviceOtaReport,
    DeviceOtaStatusRead,
    ModelReleaseRead,
)
from app.services import model_sync
from app.services.model_versions import version_reuse_reason
from app.services.notifications import notify
from app.services.quality_gate import evaluate_quality_gate, validate_manifest_evaluation

VERSION_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
CHUNK_BYTES = 1024 * 1024
MAX_MANIFEST_BYTES = 1 * 1024 * 1024
MAX_UNCOMPRESSED_MULTIPLIER = 4

logger = logging.getLogger(__name__)
router = APIRouter(prefix='/model-releases', tags=['model-releases'])
device_router = APIRouter(prefix='/device/model', tags=['device-ota'])


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def _resolve_usernames(session: Session, releases: list[ModelRelease]) -> dict[int, str]:
    user_ids = {
        uid
        for release in releases
        for uid in (release.uploaded_by, release.published_by)
        if uid is not None
    }
    if not user_ids:
        return {}
    rows = session.execute(select(User.id, User.username).where(User.id.in_(user_ids))).all()
    return {row[0]: row[1] for row in rows}


def _get_published_release(session: Session) -> ModelRelease | None:
    return session.scalar(
        select(ModelRelease)
        .where(ModelRelease.status == ReleaseStatus.PUBLISHED)
        .order_by(ModelRelease.published_at.desc(), ModelRelease.id.desc())
    )


def _to_release_read(
    release: ModelRelease,
    usernames: dict[int, str] | None = None,
    *,
    published_release: ModelRelease | None = None,
) -> ModelReleaseRead:
    lookup = usernames or {}
    manifest = json.loads(release.manifest_json)
    published_manifest = (
        json.loads(published_release.manifest_json)
        if published_release is not None and published_release.id != release.id
        else None
    )
    published_version = (
        published_release.version
        if published_release is not None and published_release.id != release.id
        else None
    )
    quality_gate = evaluate_quality_gate(
        manifest=manifest,
        release_status=ReleaseStatus(release.status),
        current_published_version=published_version,
        current_published_manifest=published_manifest,
        settings=get_settings(),
    )
    return ModelReleaseRead(
        id=release.id,
        version=release.version,
        status=ReleaseStatus(release.status),
        filename=release.filename,
        sha256=release.sha256,
        size_bytes=release.size_bytes,
        changelog=release.changelog,
        manifest=manifest,
        quality_gate=quality_gate,
        uploaded_by_username=lookup.get(release.uploaded_by) if release.uploaded_by else None,
        published_by_username=lookup.get(release.published_by) if release.published_by else None,
        created_at=_as_utc(release.created_at) or release.created_at,
        published_at=_as_utc(release.published_at),
    )


def _safe_manifest_notes(manifest: dict) -> str:
    notes = manifest.get('notes')
    return notes.strip() if isinstance(notes, str) else ''


def _normalize_member_name(raw_name: str, *, allow_empty_dir: bool = False) -> str:
    """Chuan hoa ten tep trong tar va tu choi moi duong dan vuot thu muc / co backslash."""
    if not raw_name or raw_name.startswith('/') or '\\' in raw_name or ':' in raw_name:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            'Gói nén chứa đường dẫn không an toàn',
        )
    raw_pure = PurePosixPath(raw_name)
    if raw_pure.is_absolute() or '..' in raw_pure.parts:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            'Gói nén chứa đường dẫn không an toàn',
        )

    cleaned = raw_name
    while cleaned.startswith('./'):
        cleaned = cleaned[2:]
    cleaned = cleaned.rstrip('/') if allow_empty_dir else cleaned
    if cleaned in ('', '.'):
        if allow_empty_dir:
            return ''
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            'Gói nén chứa đường dẫn không an toàn',
        )

    pure = PurePosixPath(cleaned)
    if pure.is_absolute() or '..' in pure.parts or any(part in ('', '.') for part in pure.parts):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            'Gói nén chứa đường dẫn không an toàn',
        )
    return pure.as_posix()


def _hash_stream(stream, *, max_bytes: int) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    while True:
        chunk = stream.read(CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                'Dung lượng sau giải nén của gói model vượt quá giới hạn cho phép',
            )
        digest.update(chunk)
    return digest.hexdigest(), total


def _verify_bundle_file(bundle_path: Path, *, max_uncompressed_bytes: int) -> tuple[str, dict]:
    """Kiem tra tep .tar.gz tren dia hop le, co manifest.json va khop SHA-256 tung tep."""
    try:
        with tarfile.open(bundle_path, mode='r:gz') as archive:
            members: dict[str, tarfile.TarInfo] = {}
            for member in archive.getmembers():
                if member.issym() or member.islnk():
                    raise HTTPException(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        'Gói nén không được chứa symlink hoặc hardlink',
                    )
                if member.isdev() or member.isfifo():
                    raise HTTPException(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        'Gói nén chứa tệp đặc biệt không được phép',
                    )
                if member.isdir():
                    _normalize_member_name(member.name, allow_empty_dir=True)
                    continue
                if not member.isfile():
                    raise HTTPException(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        'Gói nén chứa mục không hợp lệ',
                    )

                normalized = _normalize_member_name(member.name)
                if normalized in members:
                    raise HTTPException(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        f'Gói nén chứa nhiều tệp trùng tên "{normalized}"',
                    )
                members[normalized] = member

            manifest_member = members.get('manifest.json')
            if manifest_member is None:
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    'Gói model thiếu tệp manifest.json ở thư mục gốc',
                )
            if manifest_member.size > MAX_MANIFEST_BYTES:
                raise HTTPException(
                    status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    'Tệp manifest.json vượt quá dung lượng cho phép',
                )

            manifest_file = archive.extractfile(manifest_member)
            if manifest_file is None:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, 'Không đọc được manifest.json')
            manifest_raw = manifest_file.read(MAX_MANIFEST_BYTES + 1)
            if len(manifest_raw) > MAX_MANIFEST_BYTES:
                raise HTTPException(
                    status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    'Tệp manifest.json vượt quá dung lượng cho phép',
                )
            try:
                manifest = json.loads(manifest_raw.decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    'Tệp manifest.json không đúng định dạng JSON',
                ) from error

            if not isinstance(manifest, dict):
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, 'manifest.json phải là đối tượng JSON')

            try:
                validate_manifest_evaluation(manifest)
            except ValueError as error:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from error

            version = str(manifest.get('version', '')).strip()
            if not VERSION_RE.match(version):
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    'Trường version trong manifest.json không hợp lệ',
                )

            declared_files = manifest.get('files')
            if not isinstance(declared_files, dict) or not declared_files:
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    'manifest.json phải liệt kê ít nhất một tệp trong mục files',
                )

            normalized_declared: dict[str, str] = {}
            for rel_name, expected_hash in declared_files.items():
                if not isinstance(rel_name, str) or not isinstance(expected_hash, str):
                    raise HTTPException(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        'Mục files trong manifest.json phải là cặp chuỗi tên tệp và SHA-256',
                    )
                norm_rel = _normalize_member_name(rel_name)
                if norm_rel != rel_name or norm_rel == 'manifest.json':
                    raise HTTPException(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        f'Tên tệp "{rel_name}" trong manifest.json không hợp lệ',
                    )
                normalized_declared[norm_rel] = expected_hash

            extra_files = sorted(set(members) - {'manifest.json'} - set(normalized_declared))
            if extra_files:
                preview = ', '.join(extra_files[:5])
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    f'Gói nén chứa tệp không khai báo trong manifest.json: {preview}',
                )

            total_uncompressed = len(manifest_raw)
            if total_uncompressed > max_uncompressed_bytes:
                raise HTTPException(
                    status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    'Dung lượng sau giải nén của gói model vượt quá giới hạn cho phép',
                )

            for rel_name, expected_hash in normalized_declared.items():
                member = members.get(rel_name)
                if member is None:
                    raise HTTPException(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        f'Thiếu tệp "{rel_name}" đã khai báo trong manifest.json',
                    )
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise HTTPException(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        f'Không đọc được tệp "{rel_name}" trong gói nén',
                    )
                actual_hash, read_bytes = _hash_stream(
                    extracted,
                    max_bytes=max_uncompressed_bytes - total_uncompressed,
                )
                total_uncompressed += read_bytes
                expected = expected_hash.removeprefix('sha256:').strip().lower()
                if actual_hash != expected:
                    raise HTTPException(
                        status.HTTP_422_UNPROCESSABLE_CONTENT,
                        f'Tệp "{rel_name}" trong gói bị sai mã kiểm tra SHA-256',
                    )
    except HTTPException:
        raise
    except (tarfile.TarError, gzip.BadGzipFile, zlib.error, EOFError, OSError) as error:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            'Tệp tải lên phải là gói nén .tar.gz hợp lệ (tệp bị lỗi hoặc bị cắt cụt)',
        ) from error

    return version, manifest


async def stream_and_verify_bundle(
    upload: UploadFile,
    dest_dir: Path,
    max_bytes: int,
) -> tuple[str, dict, str, int, Path]:
    """Stream goi upload ra tep tam tren dia (tranh ngon RAM), kiem SHA-256 va manifest."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_handle = tempfile.NamedTemporaryFile(
        dir=dest_dir,
        prefix='.upload-',
        suffix='.tar.gz.tmp',
        delete=False,
    )
    tmp_path = Path(tmp_handle.name)
    digest = hashlib.sha256()
    size_bytes = 0
    try:
        with tmp_handle:
            while True:
                chunk = await upload.read(CHUNK_BYTES)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > max_bytes:
                    raise HTTPException(
                        status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        'Gói model vượt quá dung lượng cho phép',
                    )
                digest.update(chunk)
                tmp_handle.write(chunk)

        max_uncompressed = max(max_bytes * MAX_UNCOMPRESSED_MULTIPLIER, max_bytes)
        version, manifest = await run_in_threadpool(
            _verify_bundle_file,
            tmp_path,
            max_uncompressed_bytes=max_uncompressed,
        )
        return version, manifest, digest.hexdigest(), size_bytes, tmp_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


# --- Admin endpoints ---------------------------------------------------------


@router.get('', response_model=list[ModelReleaseRead], dependencies=[Depends(require_admin)])
def list_releases(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    before_id: int | None = Query(default=None, ge=1),
    session: Session = Depends(get_session),
) -> list[ModelReleaseRead]:
    stmt = select(ModelRelease)
    if before_id is not None:
        stmt = stmt.where(ModelRelease.id < before_id)
    stmt = stmt.order_by(ModelRelease.id.desc())
    if before_id is None and offset:
        stmt = stmt.offset(offset)
    rows = session.scalars(stmt.limit(limit)).all()
    published_release = _get_published_release(session)
    usernames = _resolve_usernames(session, rows)
    return [_to_release_read(row, usernames, published_release=published_release) for row in rows]


@router.post('', response_model=ModelReleaseRead, status_code=status.HTTP_201_CREATED)
async def upload_release(
    file: UploadFile = File(),
    changelog: str | None = Form(default=None),
    admin: User = Depends(require_admin),
    session: Session = Depends(get_session),
) -> ModelReleaseRead:
    settings = get_settings()
    version, manifest, bundle_sha256, size_bytes, tmp_path = await stream_and_verify_bundle(
        file,
        settings.model_releases_dir,
        settings.max_model_bundle_bytes,
    )
    reuse_reason = version_reuse_reason(session, version)
    if reuse_reason is not None:
        Path(tmp_path).unlink(missing_ok=True)
        raise HTTPException(status.HTTP_409_CONFLICT, reuse_reason)
    stored_name = f'model-v{version}-{uuid4().hex[:12]}.tar.gz'
    destination = settings.model_releases_dir / stored_name
    os.replace(tmp_path, destination)

    note_text = ((changelog or '').strip() or _safe_manifest_notes(manifest)) or None
    release = ModelRelease(
        version=version,
        status=ReleaseStatus.DRAFT,
        filename=Path(file.filename or f'pill-model-v{version}.tar.gz').name[:255],
        stored_name=stored_name,
        sha256=bundle_sha256,
        size_bytes=size_bytes,
        manifest_json=json.dumps(manifest, ensure_ascii=False),
        changelog=note_text,
        uploaded_by=admin.id,
    )
    session.add(release)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Phiên bản model "{version}" đã tồn tại',
        ) from None
    except Exception:
        session.rollback()
        destination.unlink(missing_ok=True)
        raise

    session.refresh(release)
    published_release = _get_published_release(session)
    return _to_release_read(
        release,
        _resolve_usernames(session, [release]),
        published_release=published_release,
    )


def _verify_stored_archive_integrity(release: ModelRelease) -> None:
    """Dam bao tep .tar.gz tren dia van ton tai va khop SHA-256 truoc khi xuat ban/rollback."""
    archive_path = get_settings().model_releases_dir / release.stored_name
    if not archive_path.is_file():
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Không tìm thấy tệp gói model v{release.version} trên máy chủ để xuất bản',
        )
    digest = hashlib.sha256()
    with archive_path.open('rb') as handle:
        while True:
            chunk = handle.read(CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    if digest.hexdigest() != release.sha256.lower():
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Tệp gói model v{release.version} trên đĩa bị sai mã kiểm tra SHA-256',
        )


@router.post('/{release_id}/publish', response_model=ModelReleaseRead)
def publish_release(
    release_id: int,
    confirm_dropped_targets: bool = False,
    admin: User = Depends(require_admin),
    session: Session = Depends(get_session),
) -> ModelReleaseRead:
    release = session.get(ModelRelease, release_id)
    if release is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy phiên bản model')

    _verify_stored_archive_integrity(release)

    published_release = _get_published_release(session)
    published_manifest = (
        json.loads(published_release.manifest_json)
        if published_release is not None and published_release.id != release.id
        else None
    )
    published_version = (
        published_release.version
        if published_release is not None and published_release.id != release.id
        else None
    )
    gate = evaluate_quality_gate(
        manifest=json.loads(release.manifest_json),
        release_status=ReleaseStatus(release.status),
        current_published_version=published_version,
        current_published_manifest=published_manifest,
        settings=get_settings(),
    )
    if not gate.publishable:
        detail = '; '.join(gate.reasons) or 'Phiên bản model chưa đạt cổng chất lượng để xuất bản'
        raise HTTPException(status.HTTP_409_CONFLICT, detail)
    if gate.dropped_targets and not confirm_dropped_targets:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Bản v{release.version} không có lớp thuốc {", ".join(gate.dropped_targets)} của bản đang chạy; '
            'cần xác nhận trước khi xuất bản.',
        )

    session.execute(
        update(ModelRelease)
        .where(
            ModelRelease.status == ReleaseStatus.PUBLISHED,
            ModelRelease.id != release.id,
        )
        .values(status=ReleaseStatus.ARCHIVED)
    )
    release.status = ReleaseStatus.PUBLISHED
    release.published_by = admin.id
    release.published_at = utcnow()
    notify(
        session,
        kind='model.published',
        title='Đã xuất bản phiên bản AI mới',
        message=(
            f'{admin.username} đã xuất bản model v{release.version}. '
            'Web đã báo máy đếm cập nhật; máy đang chạy mẻ thì cập nhật khi mẻ kết thúc, máy bận hoặc tắt thì web tự báo lại.'
        ),
        actor_id=admin.id,
    )
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            'Có thao tác xuất bản khác đang diễn ra, vui lòng thử lại',
        ) from None
    session.refresh(release)
    read = _to_release_read(
        release,
        _resolve_usernames(session, [release]),
        published_release=release,
    )
    # Bao Pi cap nhat ngay. Pi dang cap nhat ban khac / dang tat -> tu goi lai o nen;
    # Pi dang chay me -> goi lai khi me ket thuc (batch_state).
    read.pi_update = model_sync.request_update_now_or_later()
    return read


@router.delete('/{release_id}', status_code=status.HTTP_204_NO_CONTENT)
def delete_release(
    release_id: int,
    admin: User = Depends(require_admin),
    session: Session = Depends(get_session),
) -> None:
    """Xoa goi model (file .tar.gz va ban ghi) de giai phong o dia server.

    Khong xoa ban dang phat hanh, cung khong xoa ban ma mot Pi dang bao la dang chay:
    Pi co the chua kip len ban moi va con can tai lai ban do.
    """
    release = session.get(ModelRelease, release_id)
    if release is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy phiên bản model')
    if ReleaseStatus(release.status) is ReleaseStatus.PUBLISHED:
        raise HTTPException(status.HTTP_409_CONFLICT, 'Không thể xoá bản đang phát hành cho Raspberry Pi')
    running_on = session.scalar(
        select(DeviceOtaStatus.id).where(DeviceOtaStatus.current_version == release.version)
    )
    if running_on is not None:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Raspberry Pi đang chạy v{release.version}; đợi máy cập nhật xong rồi mới xoá',
        )
    downloading_on = session.scalar(
        select(DeviceOtaStatus.id).where(
            DeviceOtaStatus.target_version == release.version,
            DeviceOtaStatus.state.in_([DeviceOtaState.DOWNLOADING.value, DeviceOtaState.VERIFYING.value]),
        )
    )
    if downloading_on is not None:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Raspberry Pi đang tải v{release.version}; đợi máy tải xong rồi mới xoá',
        )

    was_archived = ReleaseStatus(release.status) is ReleaseStatus.ARCHIVED
    archive_path = get_settings().model_releases_dir / release.stored_name
    version = release.version
    session.execute(update(TrainingJob).where(TrainingJob.release_id == release.id).values(release_id=None))
    session.delete(release)
    notify(
        session,
        kind='model.deleted',
        title='Đã xoá gói model',
        message=(
            f'{admin.username} đã xoá gói model v{version}.'
            + (' Không thể quay lại bản này nữa.' if was_archived else '')
        ),
        actor_id=admin.id,
    )
    session.commit()
    # Xoa file sau khi commit: loi CSDL thi file van con, khong mat goi cua ban ghi con ton tai.
    # Ban ghi da xoa xong: loi xoa file (quyen, o dia) chi ghi log, khong tra 500.
    try:
        archive_path.unlink(missing_ok=True)
    except OSError as error:
        logger.warning('Da xoa ban ghi v%s nhung khong xoa duoc file %s: %s', version, archive_path, error)


@router.get('/devices', response_model=list[DeviceOtaStatusRead], dependencies=[Depends(require_admin)])
def list_device_statuses(session: Session = Depends(get_session)) -> list[DeviceOtaStatusRead]:
    machines = session.scalars(select(User).where(User.role == Role.MACHINE).order_by(User.id)).all()
    statuses = {
        row.machine_user_id: row
        for row in session.scalars(select(DeviceOtaStatus)).all()
    }
    results: list[DeviceOtaStatusRead] = []
    for machine in machines:
        record = statuses.get(machine.id)
        results.append(
            DeviceOtaStatusRead(
                machine_user_id=machine.id,
                machine_username=machine.username,
                current_version=record.current_version if record else None,
                target_version=record.target_version if record else None,
                state=DeviceOtaState(record.state) if record else DeviceOtaState.IDLE,
                last_error=record.last_error if record else None,
                updated_at=_as_utc(record.updated_at) if record else None,
            )
        )
    return results


# --- Device (Raspberry Pi) endpoints via X-API-Key ---------------------------


@device_router.get(
    '/latest',
    response_model=DeviceLatestModelRead,
    dependencies=[Depends(require_machine)],
)
def get_latest_model(session: Session = Depends(get_session)) -> DeviceLatestModelRead:
    release = session.scalar(
        select(ModelRelease)
        .where(ModelRelease.status == ReleaseStatus.PUBLISHED)
        .order_by(ModelRelease.published_at.desc(), ModelRelease.id.desc())
    )
    if release is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Chưa có phiên bản model nào được xuất bản')

    return DeviceLatestModelRead(
        version=release.version,
        sha256=release.sha256,
        size_bytes=release.size_bytes,
        download_url=f'/api/device/model/{release.version}/download',
        manifest=json.loads(release.manifest_json),
        published_at=_as_utc(release.published_at),
    )


@device_router.get('/{version}/download', dependencies=[Depends(require_machine)])
def download_model_bundle(version: str, session: Session = Depends(get_session)) -> FileResponse:
    release = session.scalar(select(ModelRelease).where(ModelRelease.version == version))
    if release is None or ReleaseStatus(release.status) is ReleaseStatus.DRAFT:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f'Không tìm thấy bản phát hành "{version}"')

    path = get_settings().model_releases_dir / release.stored_name
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy tệp gói model trên máy chủ')

    return FileResponse(
        path=path,
        media_type='application/gzip',
        filename=release.filename,
        headers={'X-Model-SHA256': release.sha256},
    )


def _notify_device_transition(
    session: Session,
    machine: User,
    *,
    previous_state: DeviceOtaState | None,
    previous_version: str | None,
    record: DeviceOtaStatus,
) -> None:
    """Bao khi thiet bi CHUYEN sang mot trang thai dang noi.

    Pi bao cao lap lai theo chu ky, nen chi bao khi trang thai hoac phien ban
    thuc su doi; neu khong moi lan Pi goi len lai sinh mot thong bao trung.
    """
    state = DeviceOtaState(record.state)
    changed = state is not previous_state or record.current_version != previous_version
    if not changed:
        return
    if state is DeviceOtaState.APPLIED and record.current_version:
        notify(
            session,
            kind='model.applied',
            level=NotificationLevel.SUCCESS,
            title='Raspberry Pi đã nhận model mới',
            message=(
                f'Thiết bị {machine.username} đã tải về, kiểm tra và áp dụng '
                f'model v{record.current_version}.'
            ),
            actor_id=machine.id,
        )
    elif state in (DeviceOtaState.FAILED, DeviceOtaState.ROLLED_BACK):
        rolled_back = state is DeviceOtaState.ROLLED_BACK
        target = f' v{record.target_version}' if record.target_version else ''
        reason = f' Lý do: {record.last_error}' if record.last_error else ''
        notify(
            session,
            kind='model.rolled_back' if rolled_back else 'model.update_failed',
            level=NotificationLevel.WARNING if rolled_back else NotificationLevel.ERROR,
            title=(
                'Raspberry Pi đã quay về model cũ' if rolled_back
                else 'Raspberry Pi cập nhật model thất bại'
            ),
            message=(
                f'Thiết bị {machine.username} không áp dụng được model{target}'
                + (f', đang chạy lại v{record.current_version}.' if rolled_back and record.current_version else '.')
                + reason
            ),
            link='/model-releases',
            audience_role=Role.ADMIN,
            actor_id=machine.id,
        )


def _apply_device_report(
    session: Session, machine: User, record: DeviceOtaStatus, payload: DeviceOtaReport
) -> None:
    previous_state = DeviceOtaState(record.state) if record.state is not None else None
    previous_version = record.current_version
    if payload.current_version is not None:
        record.current_version = payload.current_version
    record.target_version = payload.target_version
    record.state = payload.state
    record.last_error = payload.last_error
    record.updated_at = utcnow()
    _notify_device_transition(
        session,
        machine,
        previous_state=previous_state,
        previous_version=previous_version,
        record=record,
    )


@device_router.post('/report', response_model=DeviceOtaStatusRead)
def report_device_status(
    payload: DeviceOtaReport,
    machine: User = Depends(require_machine),
    session: Session = Depends(get_session),
) -> DeviceOtaStatusRead:
    record = session.scalar(
        select(DeviceOtaStatus).where(DeviceOtaStatus.machine_user_id == machine.id)
    )
    if record is None:
        record = DeviceOtaStatus(machine_user_id=machine.id)
        _apply_device_report(session, machine, record, payload)
        session.add(record)
        try:
            session.commit()
        except IntegrityError:
            # Hai bao cao dau tien cua cung thiet bi den dong thoi: cap nhat ban ghi da tao.
            session.rollback()
            record = session.scalar(
                select(DeviceOtaStatus).where(DeviceOtaStatus.machine_user_id == machine.id)
            )
            if record is None:
                raise
            _apply_device_report(session, machine, record, payload)
            session.commit()
    else:
        _apply_device_report(session, machine, record, payload)
        session.commit()

    session.refresh(record)

    return DeviceOtaStatusRead(
        machine_user_id=machine.id,
        machine_username=machine.username,
        current_version=record.current_version,
        target_version=record.target_version,
        state=DeviceOtaState(record.state),
        last_error=record.last_error,
        updated_at=_as_utc(record.updated_at),
    )
