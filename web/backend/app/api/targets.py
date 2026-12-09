import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import require_admin, require_reader
from app.config import get_settings
from app.db import get_session
from app.models import Target, TargetImage
from app.schemas.target import TargetCreate, TargetImageRead, TargetRead, clean_target_fields

router = APIRouter(prefix='/targets', tags=['targets'])

IMAGE_TYPES = {
    'image/jpeg': ('.jpg', b'\xff\xd8\xff'),
    'image/png': ('.png', b'\x89PNG\r\n\x1a\n'),
    'image/webp': ('.webp', b'RIFF'),
}


def validate_image(upload: UploadFile, content: bytes) -> str:
    content_type = upload.content_type or ''
    specification = IMAGE_TYPES.get(content_type)
    if specification is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, 'Chi nhan anh JPG, PNG hoac WebP')
    extension, signature = specification
    if not content.startswith(signature) or (content_type == 'image/webp' and content[8:12] != b'WEBP'):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, 'Noi dung tep khong dung dinh dang anh da khai bao')
    return extension


MAX_IMAGES_PER_UPLOAD = 50


@dataclass
class PreparedImage:
    original_name: str
    content_type: str
    content: bytes
    extension: str
    sha256: str


async def _read_uploads(images: list[UploadFile]) -> list[PreparedImage]:
    """Doc va kiem tra anh tai len (kieu, chu ky file, kich thuoc). Chua ghi gi xuong dia."""
    settings = get_settings()
    if not images:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, 'Chưa chọn ảnh nào')
    if len(images) > MAX_IMAGES_PER_UPLOAD:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f'Chỉ nhận tối đa {MAX_IMAGES_PER_UPLOAD} ảnh mỗi lần',
        )
    prepared: list[PreparedImage] = []
    for image in images:
        content = await image.read(settings.max_target_image_bytes + 1)
        if len(content) > settings.max_target_image_bytes:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, 'Moi anh toi da 10 MB')
        prepared.append(PreparedImage(
            original_name=Path(image.filename or 'anh-mau').name[:255],
            content_type=image.content_type or '',
            content=content,
            extension=validate_image(image, content),
            sha256=hashlib.sha256(content).hexdigest(),
        ))
    return prepared


# Bam cua file anh da luu, theo (duong dan, mtime, kich thuoc): khong doc lai file khong doi.
_hash_cache: dict[Path, tuple[float, int, str]] = {}


def _file_sha256(path: Path) -> str | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    cached = _hash_cache.get(path)
    if cached and cached[0] == stat.st_mtime and cached[1] == stat.st_size:
        return cached[2]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    _hash_cache[path] = (stat.st_mtime, stat.st_size, digest)
    return digest


def _reject_duplicates(session: Session, prepared: list[PreparedImage]) -> None:
    """409 neu co anh trung noi dung: trong cung lan tai, hoac voi anh da co o bat ky mau nao.

    Mot anh nam o hai loai thuoc lam model hoc hai nhan cho cung mot anh (vd chon nham file).
    """
    seen: dict[str, str] = {}
    for item in prepared:
        if item.sha256 in seen:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                f'Ảnh "{item.original_name}" trùng nội dung với "{seen[item.sha256]}" trong lần tải này',
            )
        seen[item.sha256] = item.original_name
    root = get_settings().target_images_dir
    rows = session.execute(
        select(TargetImage.target_id, TargetImage.stored_name, TargetImage.original_name, Target.code)
        .join(Target, Target.id == TargetImage.target_id)
    ).all()
    for target_id, stored_name, original_name, code in rows:
        digest = _file_sha256(root / str(target_id) / stored_name)
        if digest in seen:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                f'Ảnh "{seen[digest]}" đã có trong mẫu "{code}" (file "{original_name}"). '
                'Kiểm tra lại xem có chọn nhầm ảnh không.',
            )


def _write_images(session: Session, target: Target, prepared: list[PreparedImage]) -> list[Path]:
    """Ghi file va them dong TargetImage (chua commit). Tra danh sach file da ghi de don neu loi."""
    directory = get_settings().target_images_dir / str(target.id)
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    try:
        for item in prepared:
            stored_name = f'{uuid4().hex}{item.extension}'
            path = directory / stored_name
            path.write_bytes(item.content)
            written.append(path)
            session.add(TargetImage(
                target_id=target.id,
                stored_name=stored_name,
                original_name=item.original_name,
                content_type=item.content_type,
            ))
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return written


@router.get('', response_model=list[TargetRead], dependencies=[Depends(require_reader)])
def list_targets(session: Session = Depends(get_session)) -> list[Target]:
    return list(session.scalars(select(Target).order_by(Target.id)))


@router.post(
    '', response_model=TargetRead, status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_admin)],
)
def create_target(payload: TargetCreate, session: Session = Depends(get_session)) -> Target:
    target = Target(**payload.model_dump())
    session.add(target)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, f'Mã mẫu chuẩn "{payload.code}" đã tồn tại') from None
    session.refresh(target)
    return target


@router.post(
    '/with-images', response_model=TargetRead, status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_admin)],
)
async def create_target_with_images(
    code: str = Form(),
    name: str = Form(),
    recognition_label: str | None = Form(default=None),
    note: str | None = Form(default=None),
    images: list[UploadFile] = File(),
    session: Session = Depends(get_session),
) -> Target:
    """Tao mau va luu nhieu anh mau trong mot request nguyen tu."""
    try:
        fields = clean_target_fields(code, name, recognition_label, note)
    except ValueError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from None
    code = fields['code']
    settings = get_settings()
    if len(images) < settings.min_target_images:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f'Can dinh kem it nhat {settings.min_target_images} anh mau de train lai',
        )
    prepared = await _read_uploads(images)
    _reject_duplicates(session, prepared)

    target = Target(**fields)
    session.add(target)
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, f'Ma mau chuan "{code}" da ton tai') from None

    directory = settings.target_images_dir / str(target.id)
    try:
        _write_images(session, target, prepared)
        session.commit()
    except Exception:
        session.rollback()
        shutil.rmtree(directory, ignore_errors=True)
        raise
    session.refresh(target)
    return target


@router.get('/{target_id}', response_model=TargetRead, dependencies=[Depends(require_reader)])
def get_target(target_id: int, session: Session = Depends(get_session)) -> Target:
    target = session.get(Target, target_id)
    if target is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy mẫu chuẩn')
    return target


def _get_target_or_404(session: Session, target_id: int) -> Target:
    target = session.get(Target, target_id)
    if target is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy mẫu chuẩn')
    return target


@router.get(
    '/{target_id}/images', response_model=list[TargetImageRead], dependencies=[Depends(require_reader)],
)
def list_target_images(target_id: int, session: Session = Depends(get_session)) -> list[TargetImage]:
    """Danh sach anh mau cua mot loai thuoc (popup chon thuoc khi train)."""
    _get_target_or_404(session, target_id)
    return list(session.scalars(
        select(TargetImage).where(TargetImage.target_id == target_id).order_by(TargetImage.id)
    ).all())


THUMB_SIZE = 320
THUMB_DIR = '.thumbs'


def _image_file(session: Session, target_id: int, image_id: int) -> tuple[TargetImage, Path]:
    """Anh mau va duong dan file. Anh khong thuoc loai nay, file mat, hoac duong dan ra ngoai thu muc -> 404."""
    image = session.get(TargetImage, image_id)
    if image is None or image.target_id != target_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy ảnh mẫu')
    root = (get_settings().target_images_dir / str(target_id)).resolve()
    path = (root / image.stored_name).resolve()
    if path.parent != root or not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy ảnh mẫu')
    return image, path


def _original_response(image: TargetImage, path: Path) -> FileResponse:
    # Chi tra kieu anh da kiem luc tai len; gia tri la (sua tay) khong duoc thanh text/html.
    media_type = image.content_type if image.content_type in IMAGE_TYPES else 'application/octet-stream'
    return FileResponse(path, media_type=media_type, headers={'X-Content-Type-Options': 'nosniff'})


@router.get('/{target_id}/images/{image_id}', dependencies=[Depends(require_reader)])
def get_target_image(target_id: int, image_id: int, session: Session = Depends(get_session)) -> FileResponse:
    """Tra file anh mau goc (xem anh lon)."""
    return _original_response(*_image_file(session, target_id, image_id))


@router.get('/{target_id}/images/{image_id}/thumb', dependencies=[Depends(require_reader)])
def get_target_image_thumb(target_id: int, image_id: int, session: Session = Depends(get_session)) -> FileResponse:
    """Anh thu nho (canh dai THUMB_SIZE px, JPEG) cho popup chon thuoc.

    Tao lan dau roi luu o <thu muc loai>/.thumbs/ (ngoai danh sach anh trong CSDL nen khong
    lot vao dataset train). Anh khong doc duoc bang Pillow -> tra anh goc.
    """
    image, path = _image_file(session, target_id, image_id)
    thumb = path.parent / THUMB_DIR / f'{path.stem}-{THUMB_SIZE}.jpg'
    if not thumb.is_file():
        # Ghi file tam roi doi ten: hai request cung luc khong doc phai file dang ghi do.
        tmp = thumb.with_name(f'{thumb.stem}.{uuid4().hex}.tmp')
        try:
            with Image.open(path) as raw:
                small = ImageOps.exif_transpose(raw).convert('RGB')
                small.thumbnail((THUMB_SIZE, THUMB_SIZE))
                thumb.parent.mkdir(exist_ok=True)
                small.save(tmp, 'JPEG', quality=80, optimize=True)
                os.replace(tmp, thumb)
        except (OSError, Image.DecompressionBombError):
            tmp.unlink(missing_ok=True)
            return _original_response(image, path)
    return FileResponse(
        thumb,
        media_type='image/jpeg',
        headers={'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'private, max-age=86400'},
    )


@router.post(
    '/{target_id}/images', response_model=TargetRead, status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_admin)],
)
async def add_target_images(
    target_id: int,
    images: list[UploadFile] = File(),
    session: Session = Depends(get_session),
) -> Target:
    """Bo sung anh mau cho mau da co (vd thay anh chon nham). Anh trung noi dung bi tu choi."""
    target = _get_target_or_404(session, target_id)
    prepared = await _read_uploads(images)
    _reject_duplicates(session, prepared)
    written: list[Path] = []
    try:
        written = _write_images(session, target, prepared)
        session.commit()
    except Exception:
        session.rollback()
        for path in written:
            path.unlink(missing_ok=True)
        raise
    session.refresh(target)
    return target


@router.delete('/{target_id}/images/{image_id}', response_model=TargetRead, dependencies=[Depends(require_admin)])
def delete_target_image(target_id: int, image_id: int, session: Session = Depends(get_session)) -> Target:
    """Xoa mot anh mau (dong CSDL, file goc, anh thu nho). Mau phai con it nhat min_target_images anh."""
    target = _get_target_or_404(session, target_id)
    image = session.get(TargetImage, image_id)
    if image is None or image.target_id != target_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy ảnh mẫu')
    minimum = get_settings().min_target_images
    if target.image_count <= minimum:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Mẫu cần giữ ít nhất {minimum} ảnh. Thêm ảnh khác trước rồi mới xoá ảnh này.',
        )
    root = (get_settings().target_images_dir / str(target_id)).resolve()
    path = (root / image.stored_name).resolve()
    session.delete(image)
    session.commit()
    # Xoa file sau khi CSDL da commit: loi o day chi de lai file mo coi, khong lam lech CSDL.
    if path.parent == root:
        path.unlink(missing_ok=True)
        (root / THUMB_DIR / f'{path.stem}-{THUMB_SIZE}.jpg').unlink(missing_ok=True)
        _hash_cache.pop(path, None)
    session.refresh(target)
    return target
