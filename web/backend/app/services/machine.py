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

    def put(self, url: str, payload: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]: ...

    def get_bytes(self, url: str, timeout: float) -> tuple[int, bytes, str]: ...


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

    def put(self, url: str, payload: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        response = httpx.put(url, json=payload, timeout=timeout)
        return response.status_code, _json(response)

    def get_bytes(self, url: str, timeout: float) -> tuple[int, bytes, str]:
        response = httpx.get(url, timeout=timeout)
        return response.status_code, response.content, response.headers.get('content-type', '')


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
STATUS_FIELDS = ('running', 'batch_id', 'phase', 'step', 'error', 'finish', 'finish_msg', 'progress', 'results', 'model')
# Lúc predict Pi chạy 3 model NCNN chiếm hết CPU nên có thể trả lời chậm 2-3 s; chờ tối đa 5 s
# để không báo nhầm "mất kết nối". Pi trả lời nhanh thì vẫn nhận ngay (đây là mức chờ tối đa).
STATUS_TIMEOUT = 5.0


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


FALLBACK_MODEL = 'fallback'


def running_model_version(*, loaded: bool) -> str | None:
    """Phiên bản model của mẻ, đọc từ /api/status. Không bao giờ raise; không biết thì None.

    loaded=False (ngay sau lệnh bắt đầu): Pi chưa kịp nạp lại model (nạp trong luồng chạy mẻ,
    lấy bản `current`), nên `loaded_version` lúc này có thể còn là bản cũ -> dùng `version`
    (bản current sắp nạp). Đây chỉ là giá trị tạm.
    loaded=True (lúc nhận khay đầu): Pi đã nạp xong và khoá model suốt mẻ -> `loaded_version`
    là bản thật đã predict. Nạp rồi mà không có phiên bản = Pi đang dùng bundle chép tay
    (bản OTA hỏng) -> FALLBACK_MODEL.
    """
    state = status()
    if not state.get('online'):
        return None
    model = state.get('model') or {}
    if loaded and model.get('loaded'):
        version = model.get('loaded_version') or FALLBACK_MODEL
    else:
        version = model.get('version') or model.get('loaded_version')
    return str(version)[:32] if version else None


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


# --- Cấu hình máy (trang "Cấu hình máy") ---------------------------------------
# Pi giữ file cấu hình và là nơi duy nhất biết khoá nào hợp lệ, giới hạn bao
# nhiêu: nó trả kèm mô tả từng ô nhập, web chỉ vẽ lại và chuyển tiếp. Không có
# bản sao thứ hai của bảng giới hạn ở đây để rồi lệch khỏi bản trên máy.

CONFIG_SECTIONS = ('hardware', 'process', 'camera')


class MachineConfigRejected(MachineError):
    """Pi từ chối giá trị. field_errors: khoá -> lý do, để giao diện tô đúng ô."""

    def __init__(self, message: str, status_code: int, field_errors: dict[str, str]) -> None:
        super().__init__(message, status_code)
        self.field_errors = field_errors


def _unreachable(error: Exception) -> MachineError:
    logger.warning('Khong goi duoc may dem (cau hinh): %s', error)
    return MachineError('Không kết nối được máy đếm. Kiểm tra máy đã bật và cùng mạng.', 503)


def get_config() -> dict[str, Any]:
    """Cấu hình hiện tại của Pi kèm mô tả từng ô. Raise MachineError nếu không hỏi được."""
    if not is_enabled():
        return {'enabled': False}
    try:
        code, body = _transport.get(_url('/api/config'), get_settings().machine_timeout_seconds)
    except httpx.HTTPError as error:
        raise _unreachable(error) from error
    if code == 404:
        raise MachineError(
            'Chương trình trên máy đếm chưa hỗ trợ chỉnh cấu hình từ web. Cập nhật mã hardware-pi4 trên Pi.',
            502,
        )
    if code != 200 or not isinstance(body.get('sections'), list):
        raise MachineError(f'Máy đếm trả lỗi {code} khi đọc cấu hình', 502)
    return {
        'enabled': True,
        'sections': body['sections'],
        'restart_required': bool(body.get('restart_required')),
        'running': bool(body.get('running')),
    }


def save_config(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Gửi giá trị mới (hoặc {"reset": true}) cho một nhóm cấu hình."""
    if not is_enabled():
        raise MachineError('Chưa cấu hình WEB_MACHINE_URL nên không có máy đếm để chỉnh', 503)
    try:
        code, body = _transport.put(
            _url(f'/api/config/{name}'), payload, get_settings().machine_timeout_seconds
        )
    except httpx.HTTPError as error:
        raise _unreachable(error) from error
    if code == 200 and body.get('ok'):
        return {
            'enabled': True,
            'sections': body.get('sections', []),
            'restart_required': bool(body.get('restart_required')),
            'running': bool(body.get('running')),
        }
    message = str(body.get('error') or f'Máy đếm trả lỗi {code}')
    if code == 400:
        raw = body.get('errors')
        field_errors = {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
        raise MachineConfigRejected(message, 422, field_errors)
    # 409 = máy đang chạy chu trình; còn lại coi như máy lỗi.
    raise MachineError(f'Máy đếm không nhận cấu hình: {message}', 409 if code == 409 else 502)


# Pi tra loi ngay (OTA chay nen), chi can doi lau hon mot chut so voi start/stop.
UPDATE_MODEL_TIMEOUT = 10.0


def update_model() -> dict[str, Any]:
    """Nho Pi chay OTA ngay (tai ban dang phat hanh, kiem tra, doi model). Khong bao gio raise.

    state: started | busy (dang chay me / dang cap nhat) | offline | disabled | error.
    """
    if not is_enabled():
        return {'state': 'disabled', 'message': 'Chưa nối máy đếm (WEB_MACHINE_URL trống)'}
    try:
        code, body = _transport.post(_url('/api/update_model'), {}, UPDATE_MODEL_TIMEOUT)
    except httpx.HTTPError as error:
        logger.warning('Khong goi duoc may dem (cap nhat model): %s', error)
        return {'state': 'offline', 'message': 'Không kết nối được máy đếm'}
    message = str(body.get('message') or body.get('error') or f'Máy đếm trả {code}')
    if code in (200, 202) and body.get('ok'):
        return {'state': 'started', 'message': message}
    if code == 409:
        # reason: 'updating' (Pi dang cap nhat ban khac) | 'batch' (dang chay me). Pi cu khong gui -> 'batch'.
        reason = 'updating' if body.get('reason') == 'updating' else 'batch'
        return {'state': 'busy', 'message': message, 'reason': reason}
    return {'state': 'error', 'message': message}


# Anh xem truoc camera cho trang Cau hinh may: trang hoi ~1 lan/giay, nen cho ngan.
PREVIEW_TIMEOUT = 3.0


def camera_preview(overlay: bool = False) -> bytes:
    """Anh JPEG camera hien tai tu Pi. overlay=True: Pi ve khung predict gan nhat len anh.

    Raise MachineError neu khong lay duoc.
    """
    if not is_enabled():
        raise MachineError('Web chưa nối máy đếm (WEB_MACHINE_URL trống)', 409)
    try:
        code, content, content_type = _transport.get_bytes(
            _url('/api/camera/preview.jpg' + ('?overlay=1' if overlay else '')), PREVIEW_TIMEOUT
        )
    except httpx.HTTPError as error:
        raise _unreachable(error) from error
    if code == 404:
        raise MachineError('Chương trình trên máy đếm chưa có ảnh xem trước. Cập nhật mã hardware-pi4 trên Pi.', 502)
    if code != 200 or not content_type.startswith('image/jpeg'):
        raise MachineError('Camera trên máy đếm chưa có ảnh', 503 if code == 503 else 502)
    return content
