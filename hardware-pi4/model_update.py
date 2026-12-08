"""Model AI của máy đếm: đọc bản OTA đang dùng, cập nhật khi web gọi, báo OTA lúc đang chạy mẻ.

Dùng chung cho stepper2_servo1_cam.py và stepper1_servo2_cam.py.

- Model đọc từ /opt/pill-counter/models/current (bản OTA đang dùng). Chưa có bản OTA nào
  thì dùng bundle chép tay trong hf-pill/pill-ai-pi4-ncnn như trước.
- Web xuất bản model -> gọi POST /api/update_model -> ModelUpdater chạy OTA một lần
  (systemctl start pill-ota.service: tải, kiểm SHA-256, self-test, đổi current) rồi nạp lại model.
- Trong lúc chạy mẻ, ghi tệp khoá /run/pill-counter/batch.running: OTA thấy tệp này thì
  không đổi model (kể cả lần OTA chạy lúc khởi động máy).
"""
from __future__ import annotations

import json
import os
try:
    import fcntl
except ImportError:  # Windows: khong co flock, chi con tep khoa JSON
    fcntl = None
import shlex
import subprocess
import threading
import time
from datetime import datetime

MODELS_DIR = os.environ.get("PILL_MODELS_DIR", "/opt/pill-counter/models")
BATCH_LOCK_FILE = os.environ.get("PILL_BATCH_LOCK_FILE", "/run/pill-counter/batch.running")
# pill-ota.service chạy bằng root (ghi /opt/pill-counter/models). install_pi.sh cho phép đúng lệnh này qua sudo.
OTA_COMMAND = os.environ.get("PILL_OTA_COMMAND", "sudo -n systemctl start pill-ota.service")
OTA_TIMEOUT_SECONDS = float(os.environ.get("PILL_OTA_TIMEOUT_SECONDS", "900"))
# Hết thời gian chờ thì chỉ sudo/systemctl bị huỷ, pill-ota.service vẫn chạy tiếp: hỏi tới khi nó dừng hẳn.
OTA_ACTIVE_COMMAND = os.environ.get("PILL_OTA_ACTIVE_COMMAND", "systemctl is-active --quiet pill-ota.service")
OTA_ACTIVE_POLL_SECONDS = 5.0


def current_dir(models_dir: str = MODELS_DIR) -> str:
    return os.path.join(models_dir, "current")


def model_paths(pill_dir: str, models_dir: str = MODELS_DIR) -> tuple[str, str, str | None]:
    """(thư mục model, runtime-config.json, phiên bản). Ưu tiên bản OTA đang dùng."""
    cur = current_dir(models_dir)
    config = os.path.join(cur, "runtime-config.json")
    if os.path.isfile(os.path.join(cur, "manifest.json")) and os.path.isfile(config):
        return os.path.realpath(cur), config, read_version(cur)
    return fallback_paths(pill_dir)


def fallback_paths(pill_dir: str) -> tuple[str, str, None]:
    """Bundle chép tay trong hf-pill: dùng khi chưa có bản OTA hoặc bản OTA không nạp được."""
    return os.path.join(pill_dir, "bundle"), os.path.join(pill_dir, "runtime-config.json"), None


def loaded_is_stale(loaded_dir: str | None, pill_dir: str, models_dir: str = MODELS_DIR,
                    ignore: str | None = None) -> bool:
    """True nếu model đang nạp không còn là bản current (vd OTA lúc khởi động máy đã đổi current).

    ignore: bản current đã nạp lỗi (đang dùng bundle dự phòng) -> không coi là bản mới cần nạp.
    """
    if loaded_dir is None:
        return False
    target = model_paths(pill_dir, models_dir)[0]
    return target != loaded_dir and target != ignore


def read_version(release_dir: str) -> str | None:
    try:
        with open(os.path.join(release_dir, "manifest.json"), encoding="utf-8") as fh:
            return str(json.load(fh).get("version") or "").strip() or None
    except (OSError, ValueError):
        return None


def _resolved_current(models_dir: str) -> str | None:
    cur = current_dir(models_dir)
    return os.path.realpath(cur) if os.path.exists(cur) else None


def _starttime() -> dict:
    """starttime (clock ticks) cua tien trinh: OTA phan biet PID bi tai su dung sau khi may dem chet."""
    try:
        with open("/proc/self/stat", encoding="utf-8") as fh:
            return {"starttime": int(fh.read().rsplit(")", 1)[1].split()[19])}
    except (OSError, ValueError, IndexError):
        return {}


class BatchLock:
    """Tệp khoá mẻ đếm cho ota_updater.py (định dạng JSON pid + started_at mà OTA đọc được)."""

    def __init__(self, path: str = BATCH_LOCK_FILE):
        self.path = path
        self._gate = None

    def acquire(self) -> bool:
        """Ghi tệp khoá và giữ flock trên <tệp>.ota-gate suốt mẻ (ota_updater kiểm flock này ngay trước
        khi đổi current). False nếu không ghi được: mẻ vẫn chạy, nhưng OTA lúc khởi động không biết."""
        try:
            if fcntl is not None:
                # Mở chỉ đọc: tệp có thể do OTA (root, quyền 644) tạo trước; flock không cần quyền ghi.
                self._gate = os.open(self.path + ".ota-gate", os.O_RDONLY | os.O_CREAT, 0o664)
                # Chờ nếu OTA đang đổi bản đúng lúc này (vài mili giây), sau đó OTA thấy tệp khoá và hoãn.
                fcntl.flock(self._gate, fcntl.LOCK_EX)
            with open(self.path + ".tmp", "w", encoding="utf-8") as fh:
                json.dump({"pid": os.getpid(), "started_at": time.time(), **_starttime()}, fh)
            os.replace(self.path + ".tmp", self.path)
            return True
        except OSError as e:
            print(f"[Model] Không ghi được tệp khoá mẻ {self.path}: {e}")
            self._close_gate()
            return False

    def _close_gate(self):
        if self._gate is not None:
            try:
                os.close(self._gate)            # đóng tệp = nhả flock
            except OSError:
                pass
            self._gate = None

    def release(self):
        self._close_gate()
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        except OSError as e:
            print(f"[Model] Không xoá được tệp khoá mẻ {self.path}: {e}")


class ModelUpdater:
    """Chạy OTA một lần trên luồng nền rồi gọi on_switched() nếu bản model đã đổi."""

    def __init__(self, models_dir: str = MODELS_DIR, command: str = OTA_COMMAND,
                 timeout: float = OTA_TIMEOUT_SECONDS, active_command: str = OTA_ACTIVE_COMMAND,
                 poll_seconds: float = OTA_ACTIVE_POLL_SECONDS, unit_wait_seconds: float = OTA_TIMEOUT_SECONDS):
        self.models_dir = models_dir
        self.command = command
        self.timeout = timeout
        self.active_command = active_command
        self.poll_seconds = poll_seconds
        self.unit_wait_seconds = unit_wait_seconds
        self.lock = threading.Lock()
        self.updating = False
        self.last_ok: bool | None = None
        self.last_msg = ""
        self.last_at: str | None = None
        self._thread: threading.Thread | None = None

    def version(self) -> str | None:
        cur = current_dir(self.models_dir)
        return read_version(cur) if os.path.isdir(cur) else None

    def begin_batch(self, begin) -> bool:
        """Bắt đầu mẻ dưới cùng khoá với start(): mẻ và cập nhật không thể cùng qua bước kiểm tra.

        begin() đánh dấu mẻ đang chạy (để is_busy() của start() thấy ngay). False nếu đang cập nhật.
        """
        with self.lock:
            if self.updating:
                return False
            begin()
            return True

    def _wait_unit_stopped(self):
        """Đợi pill-ota.service (còn chạy sau khi hết thời gian chờ) dừng hẳn, tối đa thêm unit_wait_seconds."""
        deadline = time.monotonic() + self.unit_wait_seconds
        while time.monotonic() < deadline:
            try:
                if subprocess.run(shlex.split(self.active_command), capture_output=True,
                                  timeout=30).returncode != 0:
                    return True
            except (OSError, subprocess.SubprocessError):
                return True
            time.sleep(self.poll_seconds)
        return False

    def start(self, is_busy, on_switched) -> tuple[bool, str]:
        """is_busy() -> lý do bận (str) hoặc None. on_switched(): nạp lại model sau khi đổi bản."""
        with self.lock:
            if self.updating:
                return False, "Máy đang cập nhật model"
            reason = is_busy()
            if reason:
                return False, reason
            self.updating = True
        self._thread = threading.Thread(target=self._run, args=(on_switched,), daemon=True)
        self._thread.start()
        return True, "Đã bắt đầu cập nhật model"

    def _deferred_since(self, started: float) -> bool:
        """ota_updater ghi last-ota.json khi hoãn vì khoá mẻ (systemctl start vẫn trả 0)."""
        try:
            with open(os.path.join(self.models_dir, "last-ota.json"), encoding="utf-8") as fh:
                data = json.load(fh)
            return data.get("outcome") == "deferred" and float(data.get("at") or 0) >= started
        except (OSError, ValueError, TypeError):
            return False

    def _run(self, on_switched):
        before = _resolved_current(self.models_dir)
        started = time.time() - 1
        ok, msg = False, ""
        try:
            proc = subprocess.run(shlex.split(self.command), capture_output=True, text=True,
                                  timeout=self.timeout)
            after = _resolved_current(self.models_dir)
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
                msg = f"OTA lỗi (mã {proc.returncode}): {' | '.join(tail)}"
            elif self._deferred_since(started) and after == before:
                msg = f"Hoãn cập nhật: có tệp khoá mẻ {BATCH_LOCK_FILE} (mẻ khác hoặc khoá cũ còn sót)"
            elif after and after != before:
                on_switched()
                ok, msg = True, f"Đã chuyển sang model v{self.version()} và nạp lại"
            else:
                current = self.version()
                ok, msg = True, f"Không có bản mới (đang dùng {'v' + current if current else 'bundle chép tay'})"
        except subprocess.TimeoutExpired:
            # Giữ updating=True tới khi OTA dừng hẳn: không cho chạy mẻ trong lúc nó còn có thể đổi model.
            stopped = self._wait_unit_stopped()
            after = _resolved_current(self.models_dir)
            if after and after != before:
                on_switched()
                # OTA chậm nhưng đã đổi bản xong: báo thành công, không báo lỗi "quá thời gian".
                ok = stopped
                msg = (f"Đã chuyển sang model v{self.version()} và nạp lại (OTA chậm hơn {self.timeout:.0f}s)"
                       + ("" if stopped else ", pill-ota.service vẫn chưa dừng"))
            else:
                msg = (f"OTA quá thời gian ({self.timeout:.0f}s)"
                       + ("" if stopped else ", vẫn chưa dừng"))
        except Exception as e:  # noqa: BLE001 - báo lên web thay vì làm chết luồng
            msg = f"{type(e).__name__}: {e}"
        finally:
            with self.lock:
                self.updating = False
                self.last_ok, self.last_msg = ok, msg
                self.last_at = datetime.now().strftime("%H:%M:%S %d/%m")
            print(f"[Model] {msg}")

    def state(self) -> dict:
        return {"version": self.version(), "updating": self.updating, "last_ok": self.last_ok,
                "last_msg": self.last_msg, "last_at": self.last_at}
