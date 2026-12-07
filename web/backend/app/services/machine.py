"""Gọi máy đếm (Raspberry Pi) khi mẻ đổi trạng thái.

API phía Pi: xem hardware-pi4/API.md.

    running            -> POST <pi>/api/start {"batch_id": id}   bắt buộc thành công
    paused/done/aborted -> POST <pi>/api/stop  {"batch_id": id}   cố gắng, lỗi chỉ ghi log

Bắt đầu phải chắc chắn: Pi không nhận lệnh thì mẻ giữ nguyên trạng thái, để web
không báo "đang chạy" trong khi máy đứng yên. Dừng thì ngược lại: người vận hành
phải luôn dừng / huỷ được mẻ, kể cả khi Pi tắt hay mất mạng.

Để trống WEB_MACHINE_URL nghĩa là không có máy: web chạy như cũ, không gọi đi đâu.
"""
import logging
from typing import Any, Protocol

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


class MachineError(Exception):
    """Pi không nhận lệnh. status_code là mã nên trả cho trình duyệt."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class Transport(Protocol):
    """Tách phần gửi ra ngoài để kiểm thử không cần Pi thật.

    Trả về (mã HTTP, body JSON). Lỗi mạng thì raise httpx.HTTPError.
    """

    def post(self, url: str, payload: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]: ...

    def get(self, url: str, timeout: float) -> tuple[int, dict[str, Any]]: ...


def _json(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


class HttpTransport:
    def post(self, url: str, payload: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        response = httpx.post(url, json=payload, timeout=timeout)
        return response.status_code, _json(response)

    def get(self, url: str, timeout: float) -> tuple[int, dict[str, Any]]:
        response = httpx.get(url, timeout=timeout)
        return response.status_code, _json(response)


_transport: Transport = HttpTransport()


def set_transport(transport: Transport) -> Transport:
    """Thay transport (kiểm thử dùng). Trả về cái cũ để khôi phục."""
    global _transport
    previous = _transport
    _transport = transport
    return previous


def is_enabled() -> bool:
    return bool(get_settings().machine_url.strip())


def _url(path: str) -> str:
    return get_settings().machine_url.strip().rstrip('/') + path


def start(batch_id: int) -> None:
    """Ra lệnh Pi chạy mẻ. Raise MachineError nếu Pi không nhận."""
    if not is_enabled():
        return
    try:
        code, body = _transport.post(
            _url('/api/start'), {'batch_id': batch_id}, get_settings().machine_timeout_seconds
        )
    except httpx.HTTPError as error:
        logger.warning('Khong goi duoc may dem (start me %s): %s', batch_id, error)
        raise MachineError(
            'Không kết nối được máy đếm. Kiểm tra máy đã bật và cùng mạng.', 503
        ) from error
    if code == 200 and body.get('ok'):
        return
    message = body.get('error') or f'Máy đếm trả lỗi {code}'
    # 409 = máy đang chạy mẻ khác; 400 = Pi không nhận batch_id. Còn lại coi như máy lỗi.
    raise MachineError(f'Máy đếm không nhận lệnh: {message}', 409 if code in (400, 409) else 502)


def stop(batch_id: int) -> None:
    """Ra lệnh Pi dừng mẻ. Không bao giờ raise: lỗi chỉ ghi log."""
    if not is_enabled():
        return
    try:
        code, body = _transport.post(
            _url('/api/stop'), {'batch_id': batch_id}, get_settings().machine_timeout_seconds
        )
    except httpx.HTTPError as error:
        logger.warning('Khong goi duoc may dem (stop me %s): %s', batch_id, error)
        return
    if code != 200:
        logger.warning('May dem tu choi stop me %s: %s %s', batch_id, code, body.get('error'))


# Trường lấy từ GET <pi>/api/status, đưa nguyên cho trình duyệt.
STATUS_FIELDS = ('running', 'batch_id', 'phase', 'step', 'error', 'finish', 'finish_msg', 'progress', 'results')
# Hỏi trạng thái phải nhanh: trang mẻ hỏi vài giây một lần, Pi chậm thì coi như mất kết nối.
STATUS_TIMEOUT = 2.0


def status() -> dict[str, Any]:
    """Trạng thái máy cho trang mẻ. Không bao giờ raise."""
    if not is_enabled():
        return {'enabled': False, 'online': False}
    try:
        code, body = _transport.get(_url('/api/status'), min(STATUS_TIMEOUT, get_settings().machine_timeout_seconds))
    except httpx.HTTPError as error:
        logger.info('Khong hoi duoc trang thai may dem: %s', error)
        return {'enabled': True, 'online': False, 'message': 'Không kết nối được máy đếm'}
    if code != 200:
        return {'enabled': True, 'online': False, 'message': f'Máy đếm trả lỗi {code}'}
    return {'enabled': True, 'online': True, **{key: body.get(key) for key in STATUS_FIELDS}}


# Gui lai anh: Pi doc anh trong results/ roi gui len web 1 lan (Pi cho toi 8 s), nen cho lau hon.
RETRY_IMAGE_TIMEOUT = 15.0


def retry_image(batch_id: int, tray: int) -> str:
    """Nho Pi gui lai anh mot khay. Tra ve thong bao cua Pi; Pi khong gui duoc -> MachineError."""
    if not is_enabled():
        raise MachineError('Web chưa nối máy đếm (WEB_MACHINE_URL trống)', 409)
    try:
        code, body = _transport.post(
            _url('/api/retry_image'), {'batch_id': batch_id, 'tray': tray}, RETRY_IMAGE_TIMEOUT
        )
    except httpx.HTTPError as error:
        logger.warning('Khong goi duoc may dem (gui lai anh me %s khay %s): %s', batch_id, tray, error)
        raise MachineError('Không kết nối được máy đếm. Kiểm tra máy đã bật và cùng mạng.', 503) from error
    if code == 200 and body.get('ok'):
        return body.get('message') or 'Đã gửi lại ảnh'
    message = body.get('error') or f'Máy đếm trả lỗi {code}'
    # 404: Pi khong con anh; con lai (502...): Pi gui len web van loi.
    raise MachineError(message, 404 if code == 404 else 502)
