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


def current_dir(models_dir: str = MODELS_DIR) -> str:
    return os.path.join(models_dir, "current")


def model_paths(pill_dir: str, models_dir: str = MODELS_DIR) -> tuple[str, str, str | None]:
    """(thư mục model, runtime-config.json, phiên bản). Ưu tiên bản OTA đang dùng."""
    cur = current_dir(models_dir)
    config = os.path.join(cur, "runtime-config.json")
    if os.path.isfile(os.path.join(cur, "manifest.json")) and os.path.isfile(config):
        return os.path.realpath(cur), config, read_version(cur)
    return os.path.join(pill_dir, "bundle"), os.path.join(pill_dir, "runtime-config.json"), None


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

    def acquire(self):
        try:
            with open(self.path + ".tmp", "w", encoding="utf-8") as fh:
                json.dump({"pid": os.getpid(), "started_at": time.time(), **_starttime()}, fh)
            os.replace(self.path + ".tmp", self.path)
        except OSError as e:
            # Không ghi được khoá thì mẻ vẫn chạy; OTA chỉ chạy khi web/người gọi, máy đang chạy mẻ sẽ từ chối.
            print(f"[Model] Không ghi được tệp khoá mẻ {self.path}: {e}")

    def release(self):
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        except OSError as e:
            print(f"[Model] Không xoá được tệp khoá mẻ {self.path}: {e}")


class ModelUpdater:
    """Chạy OTA một lần trên luồng nền rồi gọi on_switched() nếu bản model đã đổi."""

    def __init__(self, models_dir: str = MODELS_DIR, command: str = OTA_COMMAND,
                 timeout: float = OTA_TIMEOUT_SECONDS):
        self.models_dir = models_dir
        self.command = command
        self.timeout = timeout
        self.lock = threading.Lock()
        self.updating = False
        self.last_ok: bool | None = None
        self.last_msg = ""
        self.last_at: str | None = None
        self._thread: threading.Thread | None = None

    def version(self) -> str | None:
        cur = current_dir(self.models_dir)
        return read_version(cur) if os.path.isdir(cur) else None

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

    def _run(self, on_switched):
        before = _resolved_current(self.models_dir)
        ok, msg = False, ""
        try:
            proc = subprocess.run(shlex.split(self.command), capture_output=True, text=True,
                                  timeout=self.timeout)
            after = _resolved_current(self.models_dir)
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
                msg = f"OTA lỗi (mã {proc.returncode}): {' | '.join(tail)}"
            elif after and after != before:
                on_switched()
                ok, msg = True, f"Đã chuyển sang model v{self.version()} và nạp lại"
            else:
                ok, msg = True, f"Không có bản mới (đang dùng v{self.version() or 'chép tay'})"
        except subprocess.TimeoutExpired:
            msg = f"OTA quá thời gian ({self.timeout:.0f}s)"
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
