"""GPU Training Worker chay tren may co GPU (vd: RTX 3060) trong cung mang LAN hoac Internet.

Luong hoat dong (khong can mo port tren may GPU):
  1. Dinh ky goi POST /api/training-jobs/claim (bang X-API-Key cua tai khoan trainer).
  2. Neu co job moi -> tai dataset.zip (anh mau nguoi dung da upload tren Web) va giai nen.
  3. Chay lenh train that (--train-cmd) hoac che do --demo de test luong LAN/local.
  4. Dong goi ket qua thanh .tar.gz bang package_model_bundle.py.
  5. Gui nguoc tep .tar.gz ve POST /api/training-jobs/{id}/complete -> Web tu tao ban nhap
     trong muc "Phien ban AI (OTA)". Ban nhap phai dat Publish Quality Gate (co evaluation.json
     tu --eval-predictions/--eval-metrics-json/--eval-cmd; hoac bat WEB_QUALITY_GATE_ALLOW_DEMO_PUBLISH=true
     khi test LAN co lap voi --demo) thi nut Xuat ban moi mo.

Vi du chay thu tren 1 may (che do --demo, can WEB_QUALITY_GATE_ALLOW_DEMO_PUBLISH=true neu muon bam Xuat ban):
    python model/scripts/train_worker.py \
        --server-url http://127.0.0.1:8000 \
        --api-key "<TRAINER_API_KEY>" \
        --demo --once
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import contextmanager
import http.client
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path, PurePosixPath

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from package_model_bundle import build_demo_files, collect_input_files, package_bundle  # noqa: E402

VERSION_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
# Ten model nhan dien di vao bien moi truong cua lenh shell: chi cho phep ky tu an toan.
RECOGNIZER_RE = re.compile(r'^[a-z0-9_]{1,32}$')
DEFAULT_RECOGNIZER = 'dinov2_small'
CHUNK_BYTES = 1024 * 1024
MAX_DATASET_ZIP_BYTES = 2 * 1024 * 1024 * 1024
MAX_EXTRACTED_DATASET_BYTES = 4 * 1024 * 1024 * 1024
# GPU training co the chay nhieu gio lien tuc; khong dung timeout ngan cua OTA.
# Co the doi qua --train-timeout hoac TRAIN_TIMEOUT_SECONDS (0 = khong gioi han).
DEFAULT_TRAIN_TIMEOUT_SECONDS = 12 * 3600
DEFAULT_CANCEL_POLL_SECONDS = 5.0
DEFAULT_HEARTBEAT_SECONDS = 20.0
DEFAULT_KILL_GRACE_SECONDS = 3.0
DEFAULT_KEEP_FAILED_JOBS = 3
LOG_TAIL_MAX_BYTES = 64 * 1024
FAILED_JOB_MARKER = '.failed_done'


class _JobCancelledError(Exception):
    """Bao hieu yeu cau train da bi huy tren server de dung ngay cay tien trinh GPU."""


def _ensure_within(root: Path, candidate: Path, label: str) -> Path:
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    if resolved_candidate != resolved_root and resolved_root not in resolved_candidate.parents:
        raise RuntimeError(f'Duong dan {label} vuot ra ngoai thu muc cho phep: {candidate}')
    return resolved_candidate


def _resolve_same_origin_url(server_url: str, path_or_url: str) -> str:
    base = urllib.parse.urlparse(server_url)
    parsed = urllib.parse.urlparse(path_or_url)
    if parsed.scheme or parsed.netloc:
        if (parsed.scheme.lower(), parsed.netloc.lower()) != (base.scheme.lower(), base.netloc.lower()):
            raise RuntimeError(f'Tu choi URL ngoai may chu goc: {path_or_url}')
        if not parsed.path.startswith('/api/'):
            raise RuntimeError(f'Duong dan API khong hop le: {path_or_url}')
        return path_or_url
    if not path_or_url.startswith('/api/'):
        raise RuntimeError(f'Duong dan API khong hop le: {path_or_url}')
    return f'{server_url}{path_or_url}'


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, expected_scheme: str, expected_netloc: str) -> None:
        super().__init__()
        self._expected_scheme = expected_scheme.lower()
        self._expected_netloc = expected_netloc.lower()

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlparse(newurl)
        if (target.scheme.lower(), target.netloc.lower()) != (
            self._expected_scheme,
            self._expected_netloc,
        ):
            raise urllib.error.HTTPError(
                newurl,
                code,
                'Tu choi chuyen huong sang may chu khac de bao ve X-API-Key',
                headers,
                fp,
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _safe_extract_zip(
    zip_path: Path,
    destination: Path,
    *,
    max_extracted_bytes: int = MAX_EXTRACTED_DATASET_BYTES,
) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    total_written = 0
    with zipfile.ZipFile(zip_path, 'r') as zf:
        for info in zf.infolist():
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise RuntimeError(f'Khong chap nhan symlink trong dataset.zip: {info.filename}')
            if info.is_dir():
                continue

            raw_name = info.filename
            if not raw_name or raw_name.startswith('/') or '\\' in raw_name or ':' in raw_name:
                raise RuntimeError(f'Duong dan khong an toan trong dataset.zip: {raw_name}')
            pure = PurePosixPath(raw_name)
            if pure.is_absolute() or '..' in pure.parts or any(part in ('', '.') for part in pure.parts):
                raise RuntimeError(f'Duong dan khong an toan trong dataset.zip: {raw_name}')

            target = destination / Path(*pure.parts)
            _ensure_within(destination, target, f'tep dataset {raw_name}')
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, 'r') as src, target.open('wb') as dst:
                while True:
                    chunk = src.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > max_extracted_bytes:
                        raise RuntimeError('Dung luong giai nen dataset vuot qua gioi han cho phep')
                    dst.write(chunk)


class TrainingWorkerClient:
    def __init__(self, server_url: str, api_key: str, timeout: float = 60.0) -> None:
        self.server_url = server_url.rstrip('/')
        parsed = urllib.parse.urlparse(self.server_url)
        if parsed.scheme not in ('http', 'https') or not parsed.netloc:
            raise ValueError(f'URL may chu khong hop le: {server_url}')
        self._parsed_server = parsed
        self.api_key = api_key
        self.timeout = timeout
        self._opener = urllib.request.build_opener(
            _SameOriginRedirectHandler(parsed.scheme, parsed.netloc)
        )

    def claim_next(self) -> dict | None:
        req = urllib.request.Request(
            f'{self.server_url}/api/training-jobs/claim',
            data=b'',
            headers={'X-API-Key': self.api_key},
            method='POST',
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            if resp.status == 204:
                return None
            return json.loads(resp.read(2 * 1024 * 1024).decode('utf-8'))

    def download_dataset(self, dataset_url: str, dest_zip: Path) -> None:
        url = _resolve_same_origin_url(self.server_url, dataset_url)
        req = urllib.request.Request(url, headers={'X-API-Key': self.api_key}, method='GET')
        dest_zip.parent.mkdir(parents=True, exist_ok=True)
        total = 0
        try:
            with self._opener.open(req, timeout=max(self.timeout, 300.0)) as resp:
                with dest_zip.open('wb') as handle:
                    while True:
                        chunk = resp.read(CHUNK_BYTES)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_DATASET_ZIP_BYTES:
                            raise RuntimeError('Tep dataset.zip vuot qua dung luong cho phep')
                        handle.write(chunk)
        except Exception:
            dest_zip.unlink(missing_ok=True)
            raise

    def complete_job(self, complete_url: str, bundle_path: Path, log: str) -> dict:
        """Stream tep .tar.gz theo khoi 1 MB de khong ngon RAM khi model nang hang tram MB."""
        url = _resolve_same_origin_url(self.server_url, complete_url)
        parsed = urllib.parse.urlparse(url)
        path_with_query = parsed.path + (f'?{parsed.query}' if parsed.query else '')
        boundary = f'----PillWorkerBoundary{uuid.uuid4().hex}'
        safe_filename = re.sub(r'[^A-Za-z0-9._-]+', '_', bundle_path.name)

        prefix = (
            f'--{boundary}\r\n'
            f'Content-Disposition: form-data; name="log"\r\n\r\n'
            f'{log}\r\n'
            f'--{boundary}\r\n'
            f'Content-Disposition: form-data; name="file"; filename="{safe_filename}"\r\n'
            f'Content-Type: application/gzip\r\n\r\n'
        ).encode('utf-8')
        suffix = f'\r\n--{boundary}--\r\n'.encode('utf-8')
        file_size = bundle_path.stat().st_size
        content_length = len(prefix) + file_size + len(suffix)

        conn_cls = http.client.HTTPSConnection if parsed.scheme == 'https' else http.client.HTTPConnection
        conn = conn_cls(parsed.hostname, parsed.port, timeout=max(self.timeout, 300.0))
        try:
            conn.putrequest('POST', path_with_query)
            conn.putheader('X-API-Key', self.api_key)
            conn.putheader('Content-Type', f'multipart/form-data; boundary={boundary}')
            conn.putheader('Content-Length', str(content_length))
            conn.endheaders()

            conn.send(prefix)
            with bundle_path.open('rb') as handle:
                while True:
                    chunk = handle.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    conn.send(chunk)
            conn.send(suffix)

            resp = conn.getresponse()
            body = resp.read(2 * 1024 * 1024)
            if resp.status < 200 or resp.status >= 300:
                detail = body.decode('utf-8', errors='replace')
                raise RuntimeError(f'Server tra loi {resp.status} khi nop goi model: {detail}')
            return json.loads(body.decode('utf-8'))
        finally:
            conn.close()

    def get_job_status(self, status_url: str) -> str | None:
        """Kiem tra trang thai job tren server (an toan da luong cho ca thread heartbeat nen)."""
        url = _resolve_same_origin_url(self.server_url, status_url)
        req = urllib.request.Request(url, headers={'X-API-Key': self.api_key}, method='GET')
        opener = urllib.request.build_opener(
            _SameOriginRedirectHandler(self._parsed_server.scheme, self._parsed_server.netloc)
        )
        try:
            with opener.open(req, timeout=min(self.timeout, 10.0)) as resp:
                payload = json.loads(resp.read(64 * 1024).decode('utf-8'))
                raw_status = payload.get('status') if isinstance(payload, dict) else None
                return str(raw_status).strip().lower() if raw_status else None
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return 'cancelled'
            return None
        except Exception:  # noqa: BLE001
            return None

    def fail_job(self, fail_url: str, log: str) -> None:
        url = _resolve_same_origin_url(self.server_url, fail_url)
        payload = json.dumps({'log': log[-3900:]}).encode('utf-8')
        req = urllib.request.Request(
            url,
            data=payload,
            headers={'X-API-Key': self.api_key, 'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with self._opener.open(req, timeout=self.timeout):
                pass
        except Exception as error:  # noqa: BLE001
            print(f'[WORKER] Khong gui duoc bao cao loi len server: {error}', file=sys.stderr)


def _create_windows_job_for_process(proc: subprocess.Popen[str]) -> int | None:
    """Gan tien trinh con vao Windows Job Object de kernel quan ly toan bo cay tien trinh chau."""
    if os.name != 'nt':
        return None
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        proc_handle = int(getattr(proc, '_handle', 0))
        if proc_handle and kernel32.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(proc_handle)):
            return int(job)
        kernel32.CloseHandle(ctypes.c_void_p(job))
    except Exception:  # noqa: BLE001
        pass
    return None


def _close_windows_job(job_handle: int | None) -> None:
    if os.name == 'nt' and job_handle:
        try:
            import ctypes

            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(job_handle))
        except Exception:  # noqa: BLE001
            pass


def _kill_windows_descendants_snapshot(root_pid: int) -> None:
    """Duyet bang tien trinh Win32 (Toolhelp32) de diet toan bo con/chau cua root_pid ma khong phu thuoc taskkill."""
    import ctypes
    from ctypes import wintypes

    TH32CS_SNAPPROCESS = 0x00000002
    PROCESS_TERMINATE = 0x0001
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ('dwSize', wintypes.DWORD),
            ('cntUsage', wintypes.DWORD),
            ('th32ProcessID', wintypes.DWORD),
            ('th32DefaultHeapID', ctypes.c_size_t),
            ('th32ModuleID', wintypes.DWORD),
            ('cntThreads', wintypes.DWORD),
            ('th32ParentProcessID', wintypes.DWORD),
            ('pcPriClassBase', ctypes.c_long),
            ('dwFlags', wintypes.DWORD),
            ('szExeFile', wintypes.WCHAR * 260),
        ]

    kernel32 = ctypes.windll.kernel32
    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel32.OpenProcess.restype = ctypes.c_void_p
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        return

    children_map: dict[int, list[int]] = {}
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if kernel32.Process32FirstW(ctypes.c_void_p(snap), ctypes.byref(entry)):
            while True:
                children_map.setdefault(int(entry.th32ParentProcessID), []).append(int(entry.th32ProcessID))
                if not kernel32.Process32NextW(ctypes.c_void_p(snap), ctypes.byref(entry)):
                    break
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(snap))

    to_kill: list[int] = []
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        to_kill.append(pid)
        stack.extend(children_map.get(pid, ()))

    # Diet tu tien trinh la (chau) nguoc len cha de khong kip sinh them tien trinh con
    for pid in reversed(to_kill):
        handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, pid)
        if handle:
            try:
                kernel32.TerminateProcess(ctypes.c_void_p(handle), 1)
            finally:
                kernel32.CloseHandle(ctypes.c_void_p(handle))


def _kill_process_tree(
    proc: subprocess.Popen,
    job_handle: int | None = None,
    *,
    grace_seconds: float = DEFAULT_KILL_GRACE_SECONDS,
) -> None:
    """Gui tin hieu dung mem (SIGTERM/CTRL_BREAK) truoc, sau do ep diet ca cay tien trinh (SIGKILL/JobObject)."""
    if os.name != 'nt':
        if grace_seconds > 0:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                grace_deadline = time.monotonic() + grace_seconds
                while time.monotonic() < grace_deadline:
                    proc.poll()
                    try:
                        os.killpg(proc.pid, 0)
                    except ProcessLookupError:
                        return
                    time.sleep(0.05)
            except ProcessLookupError:
                return
            except OSError:
                pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    else:
        if grace_seconds > 0 and proc.poll() is None:
            try:
                ctrl_break = getattr(signal, 'CTRL_BREAK_EVENT', None)
                if ctrl_break is not None:
                    proc.send_signal(ctrl_break)
                    proc.wait(timeout=min(grace_seconds, 0.5))
            except Exception:  # noqa: BLE001
                pass
        if job_handle:
            try:
                import ctypes

                ctypes.windll.kernel32.TerminateJobObject(ctypes.c_void_p(job_handle), 1)
            except Exception:  # noqa: BLE001
                pass
        try:
            _kill_windows_descendants_snapshot(proc.pid)
        except Exception:  # noqa: BLE001
            pass
        try:
            subprocess.run(
                ['taskkill', '/F', '/T', '/PID', str(proc.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except Exception:  # noqa: BLE001
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _wait_after_kill(proc: subprocess.Popen) -> None:
    try:
        proc.wait(timeout=5)
    except Exception:  # noqa: BLE001
        pass


def _read_log_tail(path: Path, max_bytes: int = LOG_TAIL_MAX_BYTES) -> str:
    """Chi doc phan duoi tep log UTF-8 tren dia de tranh tich luy hang tram MB stdout/stderr vao RAM."""
    if not path.is_file():
        return ''
    try:
        size = path.stat().st_size
        with path.open('rb') as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
            raw = handle.read(max_bytes)
        decoded = raw.decode('utf-8', errors='replace')
        return decoded.lstrip('\ufffd') if size > max_bytes else decoded
    except OSError:
        return ''


@contextmanager
def _job_heartbeat(
    ping_fn: Callable[[], object] | None,
    interval_seconds: float = DEFAULT_HEARTBEAT_SECONDS,
):
    """Duy tri nhip tim /status tren luong nen khi tai dataset, dong goi va upload goi .tar.gz lon."""
    if ping_fn is None or interval_seconds is None or interval_seconds <= 0:
        yield
        return

    stop_event = threading.Event()

    def _heartbeat_loop() -> None:
        while not stop_event.wait(interval_seconds):
            try:
                ping_fn()
            except Exception:  # noqa: BLE001
                pass

    thread = threading.Thread(target=_heartbeat_loop, name='train-worker-heartbeat', daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop_event.set()
        thread.join(timeout=2.0)


def _mark_job_failed_done(job_dir: Path) -> None:
    """Ghi tep danh dau job da ket thuc loi de prune khong xoa nham thu muc cua worker GPU khac dang chay."""
    if not job_dir.is_dir():
        return
    try:
        (job_dir / FAILED_JOB_MARKER).write_text(f'{time.time():.6f}\n', encoding='utf-8')
    except OSError:
        pass


def prune_failed_job_dirs(work_root: Path, keep_failed: int) -> None:
    """Chi giu lai toi da `keep_failed` thu muc job DA KET THUC LOI (co `.failed_done`), bo qua job dang chay."""
    if not work_root.is_dir():
        return
    limit = max(int(keep_failed), 0)
    finished_failed: list[tuple[float, Path]] = []
    for candidate in work_root.iterdir():
        if not (candidate.is_dir() and candidate.name.startswith('job_')):
            continue
        marker = candidate / FAILED_JOB_MARKER
        if not marker.is_file():
            continue
        try:
            marker_mtime = marker.stat().st_mtime
        except OSError:
            continue
        finished_failed.append((marker_mtime, candidate))

    finished_failed.sort(key=lambda item: item[0], reverse=True)
    for _mtime, stale_dir in finished_failed[limit:]:
        shutil.rmtree(stale_dir, ignore_errors=True)


def _run_train_command(
    train_cmd: str,
    *,
    env: dict[str, str],
    log_dir: Path,
    timeout: float | None,
    should_cancel: Callable[[], bool] | None = None,
    cancel_poll_seconds: float = DEFAULT_CANCEL_POLL_SECONDS,
) -> tuple[int, str, str]:
    """Chay lenh train ghi thang stdout/stderr ra tep tren dia; diet ca cay tien trinh khi timeout hoac bi huy."""
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / 'train.stdout.log'
    stderr_path = log_dir / 'train.stderr.log'

    timeout_str = (
        f'{timeout:.0f}s' if timeout is not None and timeout >= 1 else f'{timeout or 0:.2f}s'
    )
    started_at = time.monotonic()
    deadline = (started_at + timeout) if (timeout is not None and timeout > 0) else None
    poll_step = (
        float(cancel_poll_seconds)
        if (should_cancel is not None and cancel_poll_seconds is not None and cancel_poll_seconds > 0)
        else None
    )

    with stdout_path.open('wb') as stdout_file, stderr_path.open('wb') as stderr_file:
        popen_kwargs: dict = {
            'shell': True,
            'env': env,
            'stdout': stdout_file,
            'stderr': stderr_file,
        }
        if os.name != 'nt':
            popen_kwargs['start_new_session'] = True
        else:
            popen_kwargs['creationflags'] = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)

        proc = subprocess.Popen(train_cmd, **popen_kwargs)
        job_handle = _create_windows_job_for_process(proc)
        # In log train ra console ngay khi lenh train ghi (van ghi tep de gui duoi log ve Web).
        stop_echo = threading.Event()
        echo_threads = [
            threading.Thread(target=_echo_log_file, args=(path, stop_echo), daemon=True)
            for path in (stdout_path, stderr_path)
        ] if _ECHO_TRAIN_LOG else []
        for thread in echo_threads:
            thread.start()
        try:
            while True:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        _kill_process_tree(proc, job_handle)
                        _wait_after_kill(proc)
                        raise RuntimeError(f'Lenh train qua thoi gian cho phep ({timeout_str})')
                    wait_slice: float | None = min(remaining, poll_step) if poll_step is not None else remaining
                else:
                    wait_slice = poll_step

                try:
                    proc.wait(timeout=wait_slice)
                    break
                except subprocess.TimeoutExpired as error:
                    if deadline is not None and time.monotonic() >= deadline:
                        _kill_process_tree(proc, job_handle)
                        _wait_after_kill(proc)
                        raise RuntimeError(f'Lenh train qua thoi gian cho phep ({timeout_str})') from error
                    if should_cancel is not None and should_cancel():
                        _kill_process_tree(proc, job_handle)
                        _wait_after_kill(proc)
                        raise _JobCancelledError('Quan tri vien da huy yeu cau train tren Web') from None
        except (_JobCancelledError, RuntimeError):
            raise
        except BaseException:
            _kill_process_tree(proc, job_handle)
            _wait_after_kill(proc)
            raise
        finally:
            stop_echo.set()
            for thread in echo_threads:
                thread.join(5)
            _close_windows_job(job_handle)

    return proc.returncode, _read_log_tail(stdout_path), _read_log_tail(stderr_path)


# TRAIN_ECHO_LOG=0 de tat (vd chay nen, khong can xem log).
_ECHO_TRAIN_LOG = os.environ.get('TRAIN_ECHO_LOG', '1').strip().lower() not in ('0', 'false', 'no')


def _echo_log_file(path: Path, stop: threading.Event, poll_seconds: float = 0.2) -> None:
    """Doc tiep tep log trong luc lenh train chay va in tung dong ra console (giong tail -f)."""
    pending = b''
    try:
        with path.open('rb') as handle:
            while True:
                chunk = handle.read()
                if chunk:
                    pending += chunk.replace(b'\r', b'\n')
                    *lines, pending = pending.split(b'\n')
                    for line in lines:
                        if line.strip():
                            print(f'    | {line.decode("utf-8", "replace")}', flush=True)
                elif stop.is_set():
                    break
                else:
                    time.sleep(poll_seconds)
        if pending.strip():
            print(f'    | {pending.decode("utf-8", "replace")}', flush=True)
    except OSError:
        return


def process_one_job(
    *,
    client: TrainingWorkerClient,
    work_root: Path,
    demo: bool,
    train_cmd: str | None,
    allow_missing_smoke_tests: bool = False,
    train_timeout_seconds: float | None = DEFAULT_TRAIN_TIMEOUT_SECONDS,
    cancel_poll_seconds: float = DEFAULT_CANCEL_POLL_SECONDS,
    heartbeat_seconds: float = DEFAULT_HEARTBEAT_SECONDS,
    keep_failed_jobs: int = DEFAULT_KEEP_FAILED_JOBS,
) -> bool:
    job = client.claim_next()
    if job is None:
        print('[WORKER] Khong co yeu cau train nao dang cho.')
        return False

    raw_job_id = job.get('id')
    if isinstance(raw_job_id, bool) or not isinstance(raw_job_id, int) or raw_job_id <= 0:
        raise RuntimeError(f'Ma job khong hop le tu server: {raw_job_id!r}')
    job_id = raw_job_id

    version = str(job.get('target_version', '')).strip()
    if not VERSION_RE.match(version):
        client.fail_job(str(job['fail_url']), f'Phien ban muc tieu khong hop le: {version!r}')
        return True

    recognizer = str(job.get('recognizer') or DEFAULT_RECOGNIZER).strip()
    if not RECOGNIZER_RE.match(recognizer):
        client.fail_job(str(job['fail_url']), f'Model nhan dien khong hop le: {recognizer!r}')
        return True

    target_codes = [str(t['code']) for t in job.get('targets', [])]
    job_target_labels: list[str] = []
    for target in job.get('targets', []):
        label = str(target.get('recognition_label') or '').strip() or str(target.get('code') or '').strip()
        if label and label not in job_target_labels:
            job_target_labels.append(label)
    print(
        f'[WORKER] Da nhan job #{job_id}: version=v{version}, recognizer={recognizer}, '
        f'targets={target_codes}, labels={job_target_labels}'
    )

    work_root.mkdir(parents=True, exist_ok=True)
    job_dir = work_root / f'job_{job_id}_v{version}'
    _ensure_within(work_root, job_dir, 'thu muc job')
    dataset_zip = job_dir / 'dataset.zip'
    dataset_dir = job_dir / 'dataset'
    export_dir = job_dir / 'export'
    bundle_path = job_dir / f'pill-model-v{version}.tar.gz'

    status_url = str(job.get('status_url') or '').strip()
    get_status_fn = getattr(client, 'get_job_status', None)
    has_status_channel = bool(status_url and callable(get_status_fn))

    def _server_job_status() -> str | None:
        if not has_status_channel:
            return None
        return get_status_fn(status_url)

    def _is_cancelled_on_server() -> bool:
        return _server_job_status() == 'cancelled'

    heartbeat_fn = _server_job_status if has_status_channel else None
    (job_dir / FAILED_JOB_MARKER).unlink(missing_ok=True)

    try:
        with _job_heartbeat(heartbeat_fn, heartbeat_seconds):
            client.download_dataset(str(job['dataset_url']), dataset_zip)
            _safe_extract_zip(dataset_zip, dataset_dir)
        manifest = json.loads((dataset_dir / 'dataset_manifest.json').read_text(encoding='utf-8'))
        image_count = len(manifest.get('images', []))
        print(f'[WORKER] Da tai {image_count} anh mau vao {dataset_dir}')

        if _is_cancelled_on_server():
            raise _JobCancelledError('Quan tri vien da huy yeu cau train tren Web')

        evaluation_data: dict | None = None
        bundle_targets = list(job_target_labels or target_codes)
        if demo:
            bundle_kind = 'demo'
            files: dict[str, bytes | Path] = build_demo_files(version, bundle_targets)
            log_text = f'Che do demo: da dong goi v{version} tu {image_count} anh mau ({", ".join(target_codes)})'
        else:
            bundle_kind = 'production'
            if not train_cmd:
                raise RuntimeError('Can truyen --train-cmd hoac dung --demo de test luong.')
            export_dir.mkdir(parents=True, exist_ok=True)
            env = {
                **os.environ,
                'JOB_ID': str(job_id),
                'TARGET_VERSION': version,
                'DATASET_DIR': str(dataset_dir),
                'EXPORT_DIR': str(export_dir),
                # Model nhan dien nguoi dung chon tren Web (dinov2_small, convnext_femto, convnext_nano).
                'RECOGNIZER': recognizer,
                # Lenh train Python in log ngay (khong gom bo dem) de console worker hien kip thoi.
                'PYTHONUNBUFFERED': os.environ.get('PYTHONUNBUFFERED', '1'),
            }
            effective_timeout = (
                float(train_timeout_seconds)
                if train_timeout_seconds is not None and float(train_timeout_seconds) > 0
                else None
            )
            returncode, stdout_text, stderr_text = _run_train_command(
                train_cmd,
                env=env,
                log_dir=job_dir,
                timeout=effective_timeout,
                should_cancel=_is_cancelled_on_server if has_status_channel else None,
                cancel_poll_seconds=cancel_poll_seconds,
            )
            if returncode != 0:
                err_tail = (stderr_text.strip() or stdout_text.strip() or f'Lenh train loi ({returncode})')[-3900:]
                raise RuntimeError(err_tail)
            eval_json_path = export_dir / 'evaluation.json'
            if not eval_json_path.is_file():
                raise RuntimeError(
                    'Thieu evaluation.json trong EXPORT_DIR sau khi train (bundle_kind=production). '
                    'Can truyen --eval-predictions, --eval-metrics-json hoac --eval-cmd cho '
                    'run_train_and_export.py de sinh bao cao danh gia Recognition.'
                )
            evaluation_data = json.loads(eval_json_path.read_text(encoding='utf-8'))
            smoke_tests_path = export_dir / 'smoke_tests.json'
            if not smoke_tests_path.is_file():
                if not allow_missing_smoke_tests:
                    raise RuntimeError(
                        'Thieu smoke_tests.json trong EXPORT_DIR sau khi train (bundle_kind=production). '
                        'Can truyen --smoke-tests hoac --auto-smoke-tests cho run_train_and_export.py '
                        '(hoac chay model/scripts/generate_onnx_smoke_tests.py).'
                    )
                smoke_tests_data = None
            else:
                smoke_tests_data = json.loads(smoke_tests_path.read_text(encoding='utf-8'))
            config_json_path = export_dir / 'config.json'
            cfg_classes: list[str] = []
            if config_json_path.is_file():
                cfg = json.loads(config_json_path.read_text(encoding='utf-8'))
                rec_cfg = cfg.get('recognition') if isinstance(cfg, dict) else None
                raw_class_names = rec_cfg.get('class_names') if isinstance(rec_cfg, dict) else None
                if isinstance(raw_class_names, list):
                    cfg_classes = [str(item).strip() for item in raw_class_names if str(item).strip()]
            if not cfg_classes:
                raise RuntimeError(
                    'Thieu recognition.class_names trong config.json (bundle_kind=production). '
                    'Hay truyen --class-order cho run_train_and_export.py hoac khai bao recognition.class_names.'
                )
            missing_job_labels = [lbl for lbl in job_target_labels if lbl not in cfg_classes]
            if missing_job_labels:
                raise RuntimeError(
                    f'recognition.class_names trong config.json ({cfg_classes}) thieu nhan thuoc '
                    f'cua yeu cau train: {", ".join(missing_job_labels)}. '
                    'Hay cap nhat --class-order (hoac recognition.class_names) bao gom day du lop moi.'
                )
            bundle_targets = cfg_classes
            files = collect_input_files(export_dir)
            log_text = (stdout_text.strip() or f'Train thanh cong v{version} tu {image_count} anh')[-1500:]

        if _is_cancelled_on_server():
            raise _JobCancelledError('Quan tri vien da huy yeu cau train tren Web')

        with _job_heartbeat(heartbeat_fn, heartbeat_seconds):
            info = package_bundle(
                version=version,
                files=files,
                output_path=bundle_path,
                targets=bundle_targets,
                notes=job.get('note') or log_text,
                bundle_kind=bundle_kind,
                evaluation=evaluation_data,
                smoke_tests=smoke_tests_data if not demo else None,
            )
            print(
                f'[WORKER] Da dong goi {bundle_path} ({info["size_bytes"]} bytes, sha256={info["sha256"][:12]}...)'
            )
            client.complete_job(str(job['complete_url']), bundle_path, log_text)
        shutil.rmtree(job_dir, ignore_errors=True)
        print(f'[WORKER] Da gui goi v{version} ve Web Server thanh cong!')
        return True
    except _JobCancelledError as error:
        shutil.rmtree(job_dir, ignore_errors=True)
        print(f'[WORKER] Job #{job_id} da bi huy tren server; da dung tien trinh train ({error}).')
        return True
    except Exception as error:  # noqa: BLE001
        srv_status = _server_job_status()
        if srv_status == 'done':
            shutil.rmtree(job_dir, ignore_errors=True)
            print(f'[WORKER] Job #{job_id} da duoc ghi nhan DONE tren server du mat phan hoi mang; khong bao loi.')
            return True
        if srv_status == 'cancelled':
            shutil.rmtree(job_dir, ignore_errors=True)
            print(f'[WORKER] Job #{job_id} da bi huy tren server trong luc xu ly; bo qua bao loi.')
            return True
        if srv_status == 'failed':
            _mark_job_failed_done(job_dir)
            prune_failed_job_dirs(work_root, keep_failed_jobs)
            print(f'[WORKER] Job #{job_id} da o trang thai FAILED tren server.', file=sys.stderr)
            return True
        print(f'[WORKER] Job #{job_id} that bai: {error}', file=sys.stderr)
        client.fail_job(str(job['fail_url']), str(error))
        _mark_job_failed_done(job_dir)
        prune_failed_job_dirs(work_root, keep_failed_jobs)
        return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='GPU Training Worker ket noi Web Server qua LAN/Internet.')
    parser.add_argument('--server-url', default=os.environ.get('WEB_SERVER_URL', 'http://127.0.0.1:8000'))
    parser.add_argument('--api-key', default=os.environ.get('TRAINER_API_KEY', ''))
    parser.add_argument(
        '--work-dir',
        type=Path,
        default=REPO_ROOT / 'model' / 'runs' / 'worker_jobs',
    )
    parser.add_argument(
        '--train-cmd',
        default=os.environ.get('TRAIN_CMD', ''),
        help='Lenh train that (nhan bien moi truong DATASET_DIR, EXPORT_DIR, TARGET_VERSION)',
    )
    parser.add_argument('--demo', action='store_true', help='Bo qua train that, dong goi mau de test luong LAN')
    parser.add_argument(
        '--allow-missing-smoke-tests',
        action='store_true',
        help='Chi dung khi server da tat WEB_QUALITY_GATE_REQUIRE_SMOKE_TESTS=false',
    )
    parser.add_argument(
        '--train-timeout',
        type=float,
        default=float(os.environ.get('TRAIN_TIMEOUT_SECONDS', str(DEFAULT_TRAIN_TIMEOUT_SECONDS))),
        help='Gioi han thoi gian (giay) cho lenh train GPU (mac dinh 43200s = 12 gio; dat 0 de tat)',
    )
    parser.add_argument(
        '--cancel-poll-seconds',
        type=float,
        default=float(os.environ.get('TRAIN_CANCEL_POLL_SECONDS', str(DEFAULT_CANCEL_POLL_SECONDS))),
        help='Chu ky (giay) kiem tra lenh huy tu Web Server khi dang train (mac dinh 5s)',
    )
    parser.add_argument(
        '--heartbeat-seconds',
        type=float,
        default=float(os.environ.get('TRAIN_HEARTBEAT_SECONDS', str(DEFAULT_HEARTBEAT_SECONDS))),
        help='Chu ky (giay) gui nhip tim /status trong luc tai dataset, dong goi va upload goi lon (mac dinh 20s)',
    )
    parser.add_argument(
        '--keep-failed-jobs',
        type=int,
        default=int(os.environ.get('TRAIN_KEEP_FAILED_JOBS', str(DEFAULT_KEEP_FAILED_JOBS))),
        help='So thu muc job loi gan nhat giu lai de debug (mac dinh 3; job thanh cong/huy duoc xoa ngay)',
    )
    parser.add_argument('--poll-seconds', type=int, default=10)
    parser.add_argument('--once', action='store_true', help='Chi kiem tra 1 lan roi thoat')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.api_key:
        print('Thieu API key (truyen --api-key hoac dat bien TRAINER_API_KEY).', file=sys.stderr)
        return 2

    client = TrainingWorkerClient(server_url=args.server_url, api_key=args.api_key)
    if args.once:
        process_one_job(
            client=client,
            work_root=args.work_dir,
            demo=args.demo,
            train_cmd=args.train_cmd or None,
            allow_missing_smoke_tests=args.allow_missing_smoke_tests,
            train_timeout_seconds=args.train_timeout,
            cancel_poll_seconds=args.cancel_poll_seconds,
            heartbeat_seconds=args.heartbeat_seconds,
            keep_failed_jobs=args.keep_failed_jobs,
        )
        return 0

    print(f'[WORKER] Dang lang nghe yeu cau train tai {args.server_url} (moi {args.poll_seconds}s)...')
    while True:
        try:
            worked = process_one_job(
                client=client,
                work_root=args.work_dir,
                demo=args.demo,
                train_cmd=args.train_cmd or None,
                allow_missing_smoke_tests=args.allow_missing_smoke_tests,
                train_timeout_seconds=args.train_timeout,
                cancel_poll_seconds=args.cancel_poll_seconds,
                heartbeat_seconds=args.heartbeat_seconds,
                keep_failed_jobs=args.keep_failed_jobs,
            )
            if worked:
                continue
        except urllib.error.URLError as error:
            print(f'[WORKER] Chua ket noi duoc toi {args.server_url}: {error}', file=sys.stderr)
        except Exception as error:  # noqa: BLE001
            print(f'[WORKER] Loi chu ky: {error}', file=sys.stderr)
        time.sleep(max(args.poll_seconds, 3))


if __name__ == '__main__':
    raise SystemExit(main())
