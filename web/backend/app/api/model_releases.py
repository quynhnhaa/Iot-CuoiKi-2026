"""API phat hanh OTA model AI: admin upload/xuat ban, Raspberry Pi tu tai va bao cao."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import require_admin, require_machine
from app.config import get_settings
from app.db import get_session
from app.models import (
    DeviceOtaState,
    DeviceOtaStatus,
    ModelRelease,
    ReleaseStatus,
    Role,
    User,
)
from app.models.base import utcnow
from app.schemas.model_release import (
    DeviceLatestModelRead,
    DeviceOtaReport,
    DeviceOtaStatusRead,
    ModelReleaseRead,
)

VERSION_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
CHUNK_BYTES = 1024 * 1024

router = APIRouter(prefix='/model-releases', tags=['model-releases'])
device_router = APIRouter(prefix='/device/model', tags=['device-ota'])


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


def _to_release_read(release: ModelRelease, usernames: dict[int, str] | None = None) -> ModelReleaseRead:
    lookup = usernames or {}
    return ModelReleaseRead(
        id=release.id,
        version=release.version,
        status=ReleaseStatus(release.status),
        filename=release.filename,
        sha256=release.sha256,
        size_bytes=release.size_bytes,
        changelog=release.changelog,
        manifest=json.loads(release.manifest_json),
        uploaded_by_username=lookup.get(release.uploaded_by) if release.uploaded_by else None,
        published_by_username=lookup.get(release.published_by) if release.published_by else None,
        created_at=release.created_at,
        published_at=release.published_at,
    )


def _is_safe_member_name(name: str) -> bool:
    if not name or name.startswith('/') or name.startswith('\\'):
        return False
    pure = PurePosixPath(name)
    return '..' not in pure.parts


def _hash_stream(stream) -> str:
    digest = hashlib.sha256()
    while True:
        chunk = stream.read(CHUNK_BYTES)
        if not chunk:
            break
        digest.update(chunk)
    return digest.hexdigest()


def _verify_bundle_file(bundle_path: Path) -> tuple[str, dict]:
    """Kiem tra tep .tar.gz tren dia hop le, co manifest.json va khop SHA-256 tung tep."""
    try:
        archive = tarfile.open(bundle_path, mode='r:gz')
    except (tarfile.TarError, OSError) as error:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            'Tệp tải lên phải là gói nén .tar.gz hợp lệ',
        ) from error

    with archive:
        members: dict[str, tarfile.TarInfo] = {}
        for member in archive.getmembers():
            normalized = member.name.lstrip('./')
            if not _is_safe_member_name(normalized):
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    'Gói nén chứa đường dẫn không an toàn',
                )
            if member.issym() or member.islnk():
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    'Gói nén không được chứa symlink',
                )
            if member.isfile():
                members[normalized] = member

        manifest_member = members.get('manifest.json')
        if manifest_member is None:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                'Gói model thiếu tệp manifest.json ở thư mục gốc',
            )

        manifest_file = archive.extractfile(manifest_member)
        if manifest_file is None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, 'Không đọc được manifest.json')
        try:
            manifest = json.loads(manifest_file.read().decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                'Tệp manifest.json không đúng định dạng JSON',
            ) from error

        if not isinstance(manifest, dict):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, 'manifest.json phải là đối tượng JSON')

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

        for rel_name, expected_hash in declared_files.items():
            member = members.get(rel_name)
            if member is None:
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    f'Thiếu tệp "{rel_name}" đã khai báo trong manifest.json',
                )
            extracted = archive.extractfile(member)
            actual_hash = _hash_stream(extracted) if extracted else ''
            expected = str(expected_hash).removeprefix('sha256:').strip().lower()
            if actual_hash != expected:
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    f'Tệp "{rel_name}" trong gói bị sai mã kiểm tra SHA-256',
                )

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

        version, manifest = _verify_bundle_file(tmp_path)
        return version, manifest, digest.hexdigest(), size_bytes, tmp_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


# --- Admin endpoints ---------------------------------------------------------


@router.get('', response_model=list[ModelReleaseRead], dependencies=[Depends(require_admin)])
def list_releases(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
) -> list[ModelReleaseRead]:
    rows = session.scalars(
        select(ModelRelease).order_by(ModelRelease.id.desc()).offset(offset).limit(limit)
    ).all()
    usernames = _resolve_usernames(session, rows)
    return [_to_release_read(row, usernames) for row in rows]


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
    stored_name = f'model-v{version}-{uuid4().hex[:12]}.tar.gz'
    destination = settings.model_releases_dir / stored_name
    os.replace(tmp_path, destination)

    note_text = (changelog or manifest.get('notes') or '').strip() or None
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

    session.refresh(release)
    return _to_release_read(release, _resolve_usernames(session, [release]))


@router.post('/{release_id}/publish', response_model=ModelReleaseRead)
def publish_release(
    release_id: int,
    admin: User = Depends(require_admin),
    session: Session = Depends(get_session),
) -> ModelReleaseRead:
    release = session.get(ModelRelease, release_id)
    if release is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy phiên bản model')

    previously_published = session.scalars(
        select(ModelRelease).where(
            ModelRelease.status == ReleaseStatus.PUBLISHED,
            ModelRelease.id != release.id,
        )
    ).all()
    for item in previously_published:
        item.status = ReleaseStatus.ARCHIVED

    release.status = ReleaseStatus.PUBLISHED
    release.published_by = admin.id
    release.published_at = utcnow()
    session.commit()
    session.refresh(release)
    return _to_release_read(release, _resolve_usernames(session, [release]))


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
                updated_at=record.updated_at if record else None,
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
        published_at=release.published_at,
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
        session.add(record)

    if payload.current_version is not None:
        record.current_version = payload.current_version
    record.target_version = payload.target_version
    record.state = payload.state
    record.last_error = payload.last_error
    record.updated_at = utcnow()
    session.commit()
    session.refresh(record)

    return DeviceOtaStatusRead(
        machine_user_id=machine.id,
        machine_username=machine.username,
        current_version=record.current_version,
        target_version=record.target_version,
        state=DeviceOtaState(record.state),
        last_error=record.last_error,
        updated_at=record.updated_at,
    )
