"""OTA Agent chay tren Raspberry Pi: tu kiem tra, tai goi model, test kho, doi symlink A/B va tu rollback.

Khong can thu vien ben ngoai (chi dung thu vien chuan Python 3).

Vi du chay mot chu ky (dung cho systemd timer hoac test tren PC):
    python device/ota_updater.py \
        --server-url http://127.0.0.1:8000 \
        --api-key "<MACHINE_API_KEY>" \
        --models-dir ./tmp-pi-models \
        --no-systemd --once
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path, PurePosixPath

if os.name != 'nt':
    import fcntl
else:
    import msvcrt

SCRIPT_DIR = Path(__file__).resolve().parent
SELF_TEST_SCRIPT = SCRIPT_DIR / 'self_test.py'

VERSION_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
CHUNK_BYTES = 1024 * 1024
MAX_BUNDLE_BYTES = 500 * 1024 * 1024
MAX_MANIFEST_BYTES = 1 * 1024 * 1024
MAX_EXTRACTED_BYTES = 2 * 1024 * 1024 * 1024
SELF_TEST_TIMEOUT_SECONDS = 120.0
SELF_TEST_CORRUPT_EXIT_CODE = 10
SYSTEMCTL_RESTART_TIMEOUT_SECONDS = 60.0
SYSTEMCTL_STATUS_TIMEOUT_SECONDS = 15.0
DEFAULT_BATCH_LOCK_MAX_AGE_SECONDS = 4 * 3600.0
DEFAULT_CLEAR_LOCK_WAIT_SECONDS = 10.0
MAX_CONSECUTIVE_SHA_MISMATCHES = 3
MAX_CONSECUTIVE_SELFTEST_FAILURES = 3
MAX_REPORT_ERROR_CHARS = 1900


class _CorruptBundleError(RuntimeError):
    """Loi xac dinh cua ban than goi model (tar hong, sai manifest, self-test do, sai SHA nhieu lan)."""


def _truncate_report_error(last_error: str | None) -> str | None:
    """Giu phan duoi thong bao loi (<= 2000 ky tu cua DeviceOtaReport) de server khong tu choi 422."""
    if last_error is None:
        return None
    if len(last_error) <= MAX_REPORT_ERROR_CHARS:
        return last_error
    return f'…{last_error[-MAX_REPORT_ERROR_CHARS:]}'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_version(raw_version: object) -> str:
    version = str(raw_version or '').strip()
    if not VERSION_RE.match(version):
        raise RuntimeError(f'Phien ban model khong hop le: {version!r}')
    return version


def _ensure_within(root: Path, candidate: Path, label: str) -> Path:
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    if resolved_candidate != resolved_root and resolved_root not in resolved_candidate.parents:
        raise RuntimeError(f'Duong dan {label} vuot ra ngoai thu muc cho phep: {candidate}')
    return resolved_candidate


def _normalize_tar_member_name(raw_name: str, *, allow_empty_dir: bool = False) -> str:
    if not raw_name or raw_name.startswith('/') or '\\' in raw_name or ':' in raw_name:
        raise RuntimeError(f'Duong dan khong an toan trong goi: {raw_name}')
    raw_pure = PurePosixPath(raw_name)
    if raw_pure.is_absolute() or '..' in raw_pure.parts:
        raise RuntimeError(f'Duong dan khong an toan trong goi: {raw_name}')

    cleaned = raw_name
    while cleaned.startswith('./'):
        cleaned = cleaned[2:]
    cleaned = cleaned.rstrip('/') if allow_empty_dir else cleaned
    if cleaned in ('', '.'):
        if allow_empty_dir:
            return ''
        raise RuntimeError(f'Duong dan khong an toan trong goi: {raw_name}')

    pure = PurePosixPath(cleaned)
    if pure.is_absolute() or '..' in pure.parts or any(part in ('', '.') for part in pure.parts):
        raise RuntimeError(f'Duong dan khong an toan trong goi: {raw_name}')
    return pure.as_posix()


def _resolve_same_origin_url(server_url: str, path_or_url: str) -> str:
    base = urllib.parse.urlparse(server_url)
    parsed = urllib.parse.urlparse(path_or_url)
    if parsed.scheme or parsed.netloc:
        if (parsed.scheme.lower(), parsed.netloc.lower()) != (base.scheme.lower(), base.netloc.lower()):
            raise RuntimeError(f'Tu choi URL ngoai may chu goc: {path_or_url}')
        if not parsed.path.startswith('/api/'):
            raise RuntimeError(f'Duong dan tai ve khong hop le: {path_or_url}')
        return path_or_url
    if not path_or_url.startswith('/api/'):
        raise RuntimeError(f'Duong dan tai ve khong hop le: {path_or_url}')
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


class OtaClient:
    def __init__(
        self,
        server_url: str,
        api_key: str,
        timeout: float = 30.0,
        max_bundle_bytes: int = MAX_BUNDLE_BYTES,
    ) -> None:
        self.server_url = server_url.rstrip('/')
        parsed = urllib.parse.urlparse(self.server_url)
        if parsed.scheme not in ('http', 'https') or not parsed.netloc:
            raise ValueError(f'URL may chu khong hop le: {server_url}')
        self.api_key = api_key
        self.timeout = timeout
        self.max_bundle_bytes = max_bundle_bytes
        self._opener = urllib.request.build_opener(
            _SameOriginRedirectHandler(parsed.scheme, parsed.netloc)
        )

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {'X-API-Key': self.api_key}
        if extra:
            headers.update(extra)
        return headers

    def get_latest(self) -> dict | None:
        req = urllib.request.Request(
            f'{self.server_url}/api/device/model/latest',
            headers=self._headers(),
            method='GET',
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read(MAX_MANIFEST_BYTES * 2).decode('utf-8'))
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise

    def download_bundle(self, download_url: str, destination: Path) -> None:
        url = _resolve_same_origin_url(self.server_url, download_url)
        req = urllib.request.Request(url, headers=self._headers(), method='GET')
        destination.parent.mkdir(parents=True, exist_ok=True)
        total = 0
        try:
            with self._opener.open(req, timeout=max(self.timeout, 120.0)) as resp:
                expected_bytes: int | None = None
                headers = getattr(resp, 'headers', None)
                raw_cl = headers.get('Content-Length') if headers is not None else None
                if raw_cl is not None and str(raw_cl).strip():
                    try:
                        parsed_cl = int(str(raw_cl).strip())
                    except ValueError as error:
                        raise http.client.HTTPException(f'Content-Length khong hop le: {raw_cl!r}') from error
                    if parsed_cl < 0:
                        raise http.client.HTTPException(f'Content-Length am: {parsed_cl}')
                    if parsed_cl > self.max_bundle_bytes:
                        raise RuntimeError('Goi tai ve vuot qua dung luong toi da cho phep')
                    expected_bytes = parsed_cl

                with destination.open('wb') as handle:
                    while True:
                        chunk = resp.read(CHUNK_BYTES)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > self.max_bundle_bytes:
                            raise RuntimeError('Goi tai ve vuot qua dung luong toi da cho phep')
                        handle.write(chunk)

                if expected_bytes is not None and total != expected_bytes:
                    raise http.client.IncompleteRead(b'', max(expected_bytes - total, 0))
        except Exception:
            destination.unlink(missing_ok=True)
            raise

    def report(
        self,
        *,
        state: str,
        current_version: str | None = None,
        target_version: str | None = None,
        last_error: str | None = None,
    ) -> None:
        payload = json.dumps(
            {
                'current_version': current_version,
                'target_version': target_version,
                'state': state,
                'last_error': _truncate_report_error(last_error),
            }
        ).encode('utf-8')
        req = urllib.request.Request(
            f'{self.server_url}/api/device/model/report',
            data=payload,
            headers=self._headers({'Content-Type': 'application/json'}),
            method='POST',
        )
        try:
            with self._opener.open(req, timeout=self.timeout):
                pass
        except Exception as error:  # noqa: BLE001
            print(f'[OTA] Khong gui duoc bao cao ({state}): {error}', file=sys.stderr)


def safe_extract_tar_gz(
    archive_path: Path,
    destination: Path,
    *,
    max_extracted_bytes: int = MAX_EXTRACTED_BYTES,
) -> None:
    tmp_dir = destination.with_name(f'.{destination.name}.extracting')
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        with tarfile.open(archive_path, 'r:gz') as archive:
            file_members: dict[str, tarfile.TarInfo] = {}
            for member in archive.getmembers():
                if member.issym() or member.islnk():
                    raise _CorruptBundleError(f'Khong chap nhan symlink/hardlink trong goi: {member.name}')
                if member.isdev() or member.isfifo():
                    raise _CorruptBundleError(f'Khong chap nhan tep dac biet trong goi: {member.name}')
                if member.isdir():
                    try:
                        _normalize_tar_member_name(member.name, allow_empty_dir=True)
                    except RuntimeError as error:
                        raise _CorruptBundleError(str(error)) from error
                    continue
                if not member.isfile():
                    raise _CorruptBundleError(f'Muc khong hop le trong goi: {member.name}')
                try:
                    normalized = _normalize_tar_member_name(member.name)
                except RuntimeError as error:
                    raise _CorruptBundleError(str(error)) from error
                if normalized in file_members:
                    raise _CorruptBundleError(f'Goi chua tep trung ten: {normalized}')
                file_members[normalized] = member

            manifest_member = file_members.get('manifest.json')
            if manifest_member is None:
                raise _CorruptBundleError('Goi model thieu manifest.json')
            if manifest_member.size > MAX_MANIFEST_BYTES:
                raise _CorruptBundleError('manifest.json vuot qua dung luong cho phep')
            manifest_stream = archive.extractfile(manifest_member)
            if manifest_stream is None:
                raise _CorruptBundleError('Khong doc duoc manifest.json')
            manifest_raw = manifest_stream.read(MAX_MANIFEST_BYTES + 1)
            if len(manifest_raw) > MAX_MANIFEST_BYTES:
                raise _CorruptBundleError('manifest.json vuot qua dung luong cho phep')
            manifest = json.loads(manifest_raw.decode('utf-8'))
            if not isinstance(manifest, dict):
                raise _CorruptBundleError('manifest.json phai la doi tuong JSON')
            declared = manifest.get('files')
            if not isinstance(declared, dict) or not declared:
                raise _CorruptBundleError('manifest.json thieu danh sach files hop le')

            allowed_names = {'manifest.json'}
            for rel_name in declared:
                if not isinstance(rel_name, str):
                    raise _CorruptBundleError('Ten tep trong manifest.json khong hop le')
                try:
                    norm_rel = _normalize_tar_member_name(rel_name)
                except RuntimeError as error:
                    raise _CorruptBundleError(str(error)) from error
                if norm_rel != rel_name or norm_rel == 'manifest.json':
                    raise _CorruptBundleError(f'Ten tep khong hop le trong manifest.json: {rel_name}')
                allowed_names.add(norm_rel)

            extra = sorted(set(file_members) - allowed_names)
            if extra:
                raise _CorruptBundleError(
                    f'Goi chua tep khong khai bao trong manifest.json: {", ".join(extra[:5])}'
                )

            total_written = 0
            for normalized, member in file_members.items():
                pure = PurePosixPath(normalized)
                target = tmp_dir / Path(*pure.parts)
                try:
                    _ensure_within(tmp_dir, target, f'tep giai nen {normalized}')
                except RuntimeError as error:
                    raise _CorruptBundleError(str(error)) from error
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise _CorruptBundleError(f'Khong doc duoc tep trong goi: {normalized}')
                with target.open('wb') as out:
                    while True:
                        chunk = extracted.read(CHUNK_BYTES)
                        if not chunk:
                            break
                        total_written += len(chunk)
                        if total_written > max_extracted_bytes:
                            raise _CorruptBundleError('Dung luong giai nen vuot qua gioi han cho phep')
                        out.write(chunk)

        if destination.exists():
            shutil.rmtree(destination)
        os.replace(tmp_dir, destination)
    except _CorruptBundleError:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    except (
        tarfile.TarError,
        gzip.BadGzipFile,
        zlib.error,
        EOFError,
        json.JSONDecodeError,
        UnicodeDecodeError,
    ) as error:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise _CorruptBundleError(f'Goi model bi hong hoac khong dung dinh dang tar.gz: {error}') from error
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f'.{path.name}.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


@contextmanager
def _acquire_updater_lock(models_dir: Path, *, wait_seconds: float = 0.0):
    """Dam bao tai mot thoi diem chi co 1 tien trinh ota_updater thao tac tren models_dir."""
    models_dir.mkdir(parents=True, exist_ok=True)
    lock_path = models_dir / '.ota.lock'
    handle = lock_path.open('a+b')
    deadline = time.monotonic() + max(float(wait_seconds), 0.0)
    try:
        locked = False
        while True:
            if os.name != 'nt':
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except BlockingIOError:
                    pass
            else:
                try:
                    handle.seek(0)
                    if handle.tell() == 0 and lock_path.stat().st_size == 0:
                        handle.write(b'0')
                        handle.flush()
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    pass
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)

        if not locked:
            yield False
            return

        try:
            yield True
        finally:
            if os.name != 'nt':
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            else:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
    finally:
        handle.close()


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name != 'nt':
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        stat_file = Path(f'/proc/{pid}/stat')
        if stat_file.is_file():
            parts = stat_file.read_text(encoding='utf-8', errors='replace').rsplit(')', 1)
            if len(parts) == 2 and parts[1].strip().startswith('Z'):
                return False
        return True
    try:
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    except Exception:  # noqa: BLE001
        return True


def _parse_timestamp_value(raw_ts: object) -> float | None:
    if raw_ts is None or isinstance(raw_ts, bool):
        return None
    if isinstance(raw_ts, (int, float)):
        return float(raw_ts)
    if isinstance(raw_ts, str):
        text = raw_ts.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            pass
        try:
            iso_text = f'{text[:-1]}+00:00' if text.endswith(('Z', 'z')) else text
            parsed_dt = datetime.fromisoformat(iso_text)
            if parsed_dt.tzinfo is None:
                parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
            return parsed_dt.timestamp()
        except ValueError:
            return None
    return None


def _parse_lock_metadata(raw_text: str) -> tuple[int | None, float | None]:
    cleaned = raw_text.strip()
    if not cleaned:
        return None, None
    if cleaned.startswith('{'):
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            return None, None
        if not isinstance(obj, dict):
            return None, None
        pid_val: int | None = None
        raw_pid = obj.get('pid')
        if raw_pid is not None and not isinstance(raw_pid, bool):
            try:
                pid_val = int(raw_pid)
            except (ValueError, TypeError):
                pid_val = None
        raw_ts = obj.get('started_at') if obj.get('started_at') is not None else obj.get('timestamp')
        ts_val = _parse_timestamp_value(raw_ts)
        return pid_val, ts_val

    tokens = cleaned.replace(',', ' ').split()
    pid_out: int | None = None
    ts_out: float | None = None
    for tok in tokens[:2]:
        key_val = tok.split('=', 1)
        if len(key_val) == 2 and key_val[0].lower() == 'pid':
            try:
                pid_out = int(key_val[1])
            except ValueError:
                pass
        elif pid_out is None:
            try:
                pid_out = int(tok)
                continue
            except ValueError:
                pass
        if ts_out is None and len(key_val) == 1 and pid_out is not None:
            ts_out = _parse_timestamp_value(tok)
    return pid_out, ts_out


def _parse_lock_starttime_ticks(raw_text: str) -> int | None:
    """Doc truong starttime (clock ticks tu luc boot, truong 22 cua /proc/<pid>/stat) neu tep khoa co ghi."""
    cleaned = raw_text.strip()
    if not cleaned:
        return None
    if cleaned.startswith('{'):
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        raw_st = obj.get('starttime') if obj.get('starttime') is not None else obj.get('proc_starttime')
        if raw_st is not None and not isinstance(raw_st, bool):
            try:
                return int(raw_st)
            except (ValueError, TypeError):
                return None
        return None

    for tok in cleaned.replace(',', ' ').split():
        key_val = tok.split('=', 1)
        if len(key_val) == 2 and key_val[0].lower() in ('starttime', 'proc_starttime'):
            try:
                return int(key_val[1])
            except ValueError:
                return None
    return None


def read_proc_starttime_ticks(pid: int | None = None, *, proc_root: Path = Path('/proc')) -> int | None:
    """Doc truong 22 (starttime, don vi clock ticks tu luc boot) trong /proc/<pid>/stat — bat bien khi NTP chinh gio."""
    if pid is not None and pid <= 0:
        return None
    pid_stat = (proc_root / 'self' / 'stat') if pid is None else (proc_root / str(pid) / 'stat')
    if not pid_stat.is_file():
        return None
    try:
        parts = pid_stat.read_text(encoding='utf-8', errors='replace').rsplit(')', 1)
        if len(parts) != 2:
            return None
        fields_after_comm = parts[1].split()
        # Theo man 5 proc: truong thu 3 la state (index 0), truong thu 22 la starttime (index 19)
        if len(fields_after_comm) <= 19:
            return None
        return int(fields_after_comm[19])
    except (OSError, ValueError, IndexError):
        return None


def _is_batch_running(
    batch_lock_file: Path | None,
    *,
    max_age_seconds: float = DEFAULT_BATCH_LOCK_MAX_AGE_SECONDS,
    proc_root: Path = Path('/proc'),
) -> bool:
    if batch_lock_file is None or not batch_lock_file.exists():
        return False
    try:
        stat = batch_lock_file.stat()
        raw_text = batch_lock_file.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return False

    pid, started_ts = _parse_lock_metadata(raw_text)
    expected_start_ticks = _parse_lock_starttime_ticks(raw_text)
    if pid is not None:
        if not _is_pid_alive(pid):
            print(f'[OTA] Phat hien tep khoa me dem mo coi (PID={pid} da ket thuc); tu dong xoa {batch_lock_file}.')
            batch_lock_file.unlink(missing_ok=True)
            return False
        if expected_start_ticks is not None:
            actual_start_ticks = read_proc_starttime_ticks(pid, proc_root=proc_root)
            if actual_start_ticks is not None and actual_start_ticks != expected_start_ticks:
                print(
                    f'[OTA] Phat hien PID={pid} da duoc tai su dung '
                    f'(starttime={actual_start_ticks} != {expected_start_ticks}); tu dong xoa {batch_lock_file}.'
                )
                batch_lock_file.unlink(missing_ok=True)
                return False
        return True

    ref_ts = started_ts if started_ts is not None else stat.st_mtime
    if max_age_seconds > 0 and (time.time() - ref_ts) > max_age_seconds:
        print(
            f'[OTA] Tep khoa me dem khong co PID va qua han (> {max_age_seconds:.0f}s); '
            f'coi la mo coi va xoa {batch_lock_file}.'
        )
        batch_lock_file.unlink(missing_ok=True)
        return False

    return True


def read_current_version(models_dir: Path) -> str | None:
    current_link = models_dir / 'current'
    manifest = current_link / 'manifest.json'
    if manifest.is_file():
        return str(json.loads(manifest.read_text(encoding='utf-8')).get('version', '')).strip() or None
    if current_link.is_symlink():
        # Symlink current ton tai nhung bi dut hoac thieu manifest.json -> khong roi ve current.txt
        return None
    pointer_file = models_dir / 'current.txt'
    if pointer_file.is_file():
        return pointer_file.read_text(encoding='utf-8').strip() or None
    return None


def _resolve_symlink_target(link_path: Path, target_dir: Path) -> Path:
    """Tinh dich symlink an toan ngay ca khi truyen duong dan tuong doi hoac link_path da la symlink cu."""
    resolved_parent = link_path.parent.resolve()
    resolved_target = target_dir.resolve()
    try:
        return Path(os.path.relpath(resolved_target, resolved_parent))
    except ValueError:
        # Khac o dia tren Windows -> giu duong dan tuyet doi da resolve
        return resolved_target


def _atomic_point_symlink(link_path: Path, target_dir: Path) -> None:
    """Doi symlink nguyen tu tren Linux; tren Windows (khong co quyen symlink) dung tep con tro."""
    symlink_target = _resolve_symlink_target(link_path, target_dir)
    if os.name != 'nt':
        tmp_link = link_path.with_name(f'.{link_path.name}.tmp')
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        tmp_link.symlink_to(symlink_target, target_is_directory=True)
        os.replace(tmp_link, link_path)
        return

    # Windows fallback: thu symlink, neu thieu quyen thi luu duong dan vao file .txt
    try:
        if link_path.exists() or link_path.is_symlink():
            if link_path.is_symlink() or link_path.is_file():
                link_path.unlink()
            else:
                shutil.rmtree(link_path)
        link_path.symlink_to(symlink_target, target_is_directory=True)
    except OSError:
        _atomic_write_text(link_path.with_suffix('.txt'), target_dir.resolve().name.removeprefix('v'))


def _clear_current_release(models_dir: Path) -> None:
    """Xoa con tro current khi ban cai dat dau tien that bai luc khoi dong service."""
    current_link = models_dir / 'current'
    if current_link.is_symlink() or current_link.is_file():
        current_link.unlink(missing_ok=True)
    (models_dir / 'current.txt').unlink(missing_ok=True)


OUTCOME_FILE_NAME = 'last-ota.json'


def _write_outcome(models_dir: Path, outcome: str, version: str | None) -> None:
    """Ghi ket qua lan OTA cho chuong trinh may dem (systemctl start khong tra ve stdout/ma thoat rieng).

    Hien chi ghi 'deferred' (hoan vi dang chay me): may dem khong bao nham la 'khong co ban moi'.
    """
    try:
        _atomic_write_text(
            models_dir / OUTCOME_FILE_NAME,
            json.dumps({'outcome': outcome, 'version': version, 'at': time.time()}),
        )
    except OSError as error:
        print(f'[OTA] Khong ghi duoc {OUTCOME_FILE_NAME}: {error}')


def switch_release(models_dir: Path, new_release_dir: Path) -> Path | None:
    resolved_models = models_dir.resolve()
    resolved_new = new_release_dir.resolve()
    current_link = resolved_models / 'current'
    previous_link = resolved_models / 'previous'
    old_target: Path | None = None

    if current_link.is_symlink():
        candidate = current_link.resolve()
        if candidate.is_dir():
            old_target = candidate
            _atomic_point_symlink(previous_link, old_target)
    elif (resolved_models / 'current.txt').is_file():
        old_ver = (resolved_models / 'current.txt').read_text(encoding='utf-8').strip()
        if VERSION_RE.match(old_ver):
            candidate = resolved_models / 'releases' / f'v{old_ver}'
            if candidate.is_dir():
                old_target = candidate.resolve()
                _atomic_write_text(resolved_models / 'previous.txt', old_ver)

    _atomic_point_symlink(current_link, resolved_new)
    _atomic_write_text(resolved_models / 'current.txt', resolved_new.name.removeprefix('v'))
    # prune_old_releases xep theo mtime: ban vua dung (ke ca thu muc giai nen tu chu ky truoc) la moi nhat.
    try:
        os.utime(resolved_new)
    except OSError:
        pass
    return old_target


def rollback_release(models_dir: Path, old_target: Path) -> None:
    """Khoi phuc current ve old_target ma khong ghi de previous bang ban vua loi."""
    resolved_models = models_dir.resolve()
    resolved_old = old_target.resolve()
    current_link = resolved_models / 'current'
    _atomic_point_symlink(current_link, resolved_old)
    _atomic_write_text(resolved_models / 'current.txt', resolved_old.name.removeprefix('v'))


def restart_and_check_service(service_name: str, wait_seconds: float) -> tuple[bool, str]:
    try:
        restart = subprocess.run(
            ['systemctl', 'restart', service_name],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=SYSTEMCTL_RESTART_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (
            False,
            f'systemctl restart {service_name} qua thoi gian ({SYSTEMCTL_RESTART_TIMEOUT_SECONDS:.0f}s)',
        )
    if restart.returncode != 0:
        return False, f'systemctl restart that bai: {restart.stderr.strip()}'

    time.sleep(wait_seconds)
    try:
        status = subprocess.run(
            ['systemctl', 'is-active', service_name],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=SYSTEMCTL_STATUS_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (
            False,
            f'systemctl is-active {service_name} qua thoi gian ({SYSTEMCTL_STATUS_TIMEOUT_SECONDS:.0f}s)',
        )
    if status.returncode != 0 or status.stdout.strip() != 'active':
        return False, f'Service {service_name} khong hoat dong sau restart: {status.stdout.strip()}'
    return True, ''


def _manifest_file_hashes(release_dir: Path) -> dict[str, str]:
    """Doc manifest.files cua mot ban: {duong dan tuong doi: sha256 hex}. Loi -> {}."""
    try:
        manifest = json.loads((release_dir / 'manifest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    files = manifest.get('files') if isinstance(manifest, dict) else None
    if not isinstance(files, dict):
        return {}
    hashes: dict[str, str] = {}
    for name, digest in files.items():
        value = str(digest).strip().lower().removeprefix('sha256:')
        if isinstance(name, str) and len(value) == 64:
            hashes[name] = value
    return hashes


def dedupe_release_files(new_release_dir: Path, releases_dir: Path) -> int:
    """Thay file trung noi dung voi ban cu bang hard link (detector/defect giong het moi ban).

    Moi ban van du file va doc lap: xoa ban cu chi bot 1 lien ket, file van con cho ban kia.
    Chi lien ket khi SHA-256 cua file cu (tinh lai that, khong tin manifest) khop SHA cua ban moi.
    Loi (khac o dia, he thong file khong ho tro...) thi giu ban sao nhu cu. Tra ve so byte tiet kiem.
    """
    wanted = _manifest_file_hashes(new_release_dir)
    if not wanted or not releases_dir.is_dir():
        return 0
    new_resolved = new_release_dir.resolve()
    # sha -> file cu da xac minh noi dung
    sources: dict[str, Path] = {}
    checked: set[Path] = set()
    for other in sorted(releases_dir.iterdir()):
        if not other.is_dir() or other.name.startswith('.') or other.resolve() == new_resolved:
            continue
        for name, digest in _manifest_file_hashes(other).items():
            if digest in sources or digest not in wanted.values():
                continue
            candidate = other / name
            try:
                candidate = _ensure_within(other, candidate, 'tep ban cu')
            except RuntimeError:
                continue
            if candidate in checked or not candidate.is_file() or candidate.is_symlink():
                continue
            checked.add(candidate)
            if sha256_file(candidate) == digest:
                sources[digest] = candidate

    saved = 0
    for name, digest in wanted.items():
        source = sources.get(digest)
        try:
            target = _ensure_within(new_release_dir, new_release_dir / name, 'tep ban moi')
        except RuntimeError:
            continue
        if source is None or not target.is_file() or target.is_symlink():
            continue
        tmp = target.with_name(f'.{target.name}.link-tmp')
        try:
            if os.path.samefile(source, target):
                continue
            # File moi cung phai dung la noi dung do: khong de hard link che mat goi khai sai SHA.
            if sha256_file(target) != digest:
                continue
            size = target.stat().st_size
            tmp.unlink(missing_ok=True)
            os.link(source, tmp)
            os.replace(tmp, target)
            saved += size
        except OSError as error:
            tmp.unlink(missing_ok=True)
            print(f'[OTA] Khong tao duoc hard link cho {name} ({error}); giu ban sao.')
    if saved:
        print(f'[OTA] Dung chung {saved / 1024 / 1024:.1f} MB voi ban cu (hard link).')
    return saved


def prune_old_releases(models_dir: Path, keep: int, protected: set[Path]) -> None:
    releases_dir = models_dir / 'releases'
    if not releases_dir.is_dir():
        return
    dirs = sorted(
        [item for item in releases_dir.iterdir() if item.is_dir() and not item.name.startswith('.')],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old_dir in dirs[keep:]:
        if old_dir.resolve() not in protected:
            shutil.rmtree(old_dir, ignore_errors=True)


def _resolve_self_test_python(explicit_python: str | Path | None = None) -> str:
    if explicit_python is not None and str(explicit_python).strip():
        return str(explicit_python).strip()
    env_python = os.environ.get('OTA_SELF_TEST_PYTHON', '').strip()
    return env_python or sys.executable


def _run_self_test(
    release_dir: Path,
    *,
    self_test_python: str | Path | None = None,
    timeout: float = SELF_TEST_TIMEOUT_SECONDS,
) -> None:
    python_bin = _resolve_self_test_python(self_test_python)
    try:
        test_proc = subprocess.run(
            [python_bin, str(SELF_TEST_SCRIPT), '--model-dir', str(release_dir)],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        # Timeout khi Raspberry Pi dang ban CPU la loi tam thoi, thu lai o chu ky sau (khong ghi .failed).
        raise RuntimeError(f'Self-test qua thoi gian ({timeout:.0f}s)') from error
    if test_proc.returncode != 0:
        detail = test_proc.stderr.strip() or test_proc.stdout.strip() or f'Self-test that bai (exit={test_proc.returncode})'
        if test_proc.returncode == SELF_TEST_CORRUPT_EXIT_CODE:
            raise _CorruptBundleError(detail)
        raise RuntimeError(detail)


def _record_failure_streak(counter_marker: Path, expected_sha: str) -> int:
    streak = 1
    if counter_marker.is_file():
        try:
            prev = json.loads(counter_marker.read_text(encoding='utf-8'))
            if isinstance(prev, dict) and str(prev.get('sha256', '')).strip().lower() == expected_sha:
                streak = int(prev.get('count', 0)) + 1
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            streak = 1
    try:
        counter_marker.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(counter_marker, json.dumps({'sha256': expected_sha, 'count': streak}))
    except OSError:
        pass
    return streak


def _marker_matches_sha(marker: Path, expected_sha: str) -> bool:
    if not expected_sha or not marker.is_file():
        return False
    try:
        return marker.read_text(encoding='utf-8').strip().lower() == expected_sha
    except OSError:
        return False


def clear_failed_markers(
    models_dir: Path,
    version: str | None = None,
    *,
    lock_wait_seconds: float = DEFAULT_CLEAR_LOCK_WAIT_SECONDS,
) -> list[Path]:
    """Xoa tep cach ly .failed (va cac bo dem loi) duoi khoa .ota.lock de khong dua voi chu ky OTA."""
    resolved_models = models_dir.resolve()
    with _acquire_updater_lock(resolved_models, wait_seconds=lock_wait_seconds) as acquired:
        if not acquired:
            raise RuntimeError(
                'Khong the xoa .failed vi mot tien trinh ota_updater khac dang giu khoa cap nhat.'
            )
        staging_dir = resolved_models / 'staging'
        if not staging_dir.is_dir():
            return []
        removed: list[Path] = []
        if version is not None:
            clean_ver = validate_version(version)
            candidates = [staging_dir / f'v{clean_ver}.failed']
            aux_counters = [
                staging_dir / f'v{clean_ver}.sha_failures',
                staging_dir / f'v{clean_ver}.selftest_failures',
            ]
        else:
            candidates = sorted(staging_dir.glob('*.failed'))
            aux_counters = sorted(staging_dir.glob('*.sha_failures')) + sorted(
                staging_dir.glob('*.selftest_failures')
            )
        for path in candidates:
            if path.is_file():
                path.unlink(missing_ok=True)
                removed.append(path)
        for counter_path in aux_counters:
            counter_path.unlink(missing_ok=True)
        return removed


def run_once(
    *,
    client: OtaClient,
    models_dir: Path,
    batch_lock_file: Path | None,
    service_name: str,
    use_systemd: bool,
    health_wait_seconds: float,
    keep_releases: int,
    self_test_python: str | Path | None = None,
    batch_lock_max_age_seconds: float = DEFAULT_BATCH_LOCK_MAX_AGE_SECONDS,
) -> int:
    resolved_models = models_dir.resolve()
    resolved_models.mkdir(parents=True, exist_ok=True)
    with _acquire_updater_lock(resolved_models) as acquired:
        if not acquired:
            print('[OTA] Mot tien trinh cap nhat khac dang chay; bo qua chu ky nay.')
            return 0
        return _run_once_locked(
            client=client,
            models_dir=resolved_models,
            batch_lock_file=batch_lock_file,
            service_name=service_name,
            use_systemd=use_systemd,
            health_wait_seconds=health_wait_seconds,
            keep_releases=keep_releases,
            self_test_python=self_test_python,
            batch_lock_max_age_seconds=batch_lock_max_age_seconds,
        )


def _run_once_locked(
    *,
    client: OtaClient,
    models_dir: Path,
    batch_lock_file: Path | None,
    service_name: str,
    use_systemd: bool,
    health_wait_seconds: float,
    keep_releases: int,
    self_test_python: str | Path | None = None,
    batch_lock_max_age_seconds: float = DEFAULT_BATCH_LOCK_MAX_AGE_SECONDS,
) -> int:
    models_dir = models_dir.resolve()
    staging_dir = models_dir / 'staging'
    releases_dir = models_dir / 'releases'
    releases_dir.mkdir(parents=True, exist_ok=True)

    current_version = read_current_version(models_dir)
    latest = client.get_latest()
    if latest is None:
        print('[OTA] Chua co phien ban nao duoc xuat ban tren server.')
        return 0

    target_version = validate_version(latest.get('version'))
    expected_sha = str(latest.get('sha256', '')).strip().lower()
    if current_version == target_version:
        print(f'[OTA] Dang chay ban moi nhat v{current_version}.')
        client.report(state='applied', current_version=current_version, target_version=target_version)
        return 0

    new_release_dir = (releases_dir / f'v{target_version}').resolve()
    _ensure_within(releases_dir, new_release_dir, 'thu muc release')
    extracted_marker = staging_dir / f'v{target_version}.extracted'
    verified_marker = staging_dir / f'v{target_version}.verified'
    failed_marker = staging_dir / f'v{target_version}.failed'
    sha_fail_marker = staging_dir / f'v{target_version}.sha_failures'
    selftest_fail_marker = staging_dir / f'v{target_version}.selftest_failures'
    _ensure_within(staging_dir, extracted_marker, 'tep danh dau extracted')
    _ensure_within(staging_dir, verified_marker, 'tep danh dau verified')
    _ensure_within(staging_dir, failed_marker, 'tep danh dau failed')
    _ensure_within(staging_dir, sha_fail_marker, 'tep dem sai sha')
    _ensure_within(staging_dir, selftest_fail_marker, 'tep dem loi self-test')

    if _marker_matches_sha(failed_marker, expected_sha):
        print(
            f'[OTA] Bo qua ban v{target_version} (sha256={expected_sha[:12]}...) '
            'vi da bi cach ly do loi xac dinh o chu ky truoc (chay --clear-failed neu muon thu lai).'
        )
        return 0

    # Cong idle som: khong tai, giai nen hay chay self-test ONNX tranh CPU khi may dang dem thuoc.
    if _is_batch_running(batch_lock_file, max_age_seconds=batch_lock_max_age_seconds):
        print(f'[OTA] May dang chay me ({batch_lock_file} ton tai). Hoan cap nhat ban v{target_version}.')
        client.report(state='idle', current_version=current_version, target_version=target_version)
        _write_outcome(models_dir, 'deferred', target_version)
        return 0

    already_extracted = new_release_dir.is_dir() and (
        _marker_matches_sha(extracted_marker, expected_sha)
        or _marker_matches_sha(verified_marker, expected_sha)
    )
    bundle_path = staging_dir / f'pill-model-v{target_version}.tar.gz'
    _ensure_within(staging_dir, bundle_path, 'tep goi tai ve')
    extracted_ok = already_extracted

    try:
        if already_extracted:
            print(f'[OTA] Tai su dung ban v{target_version} da tai va kiem tra SHA truoc do.')
            client.report(state='verifying', current_version=current_version, target_version=target_version)
        else:
            print(f'[OTA] Phat hien ban moi: v{target_version} (hien tai: {current_version or "chua co"})')
            client.report(state='downloading', current_version=current_version, target_version=target_version)
            client.download_bundle(str(latest['download_url']), bundle_path)
            actual_sha = sha256_file(bundle_path)
            if actual_sha != expected_sha:
                streak = _record_failure_streak(sha_fail_marker, expected_sha)
                if streak >= MAX_CONSECUTIVE_SHA_MISMATCHES:
                    sha_fail_marker.unlink(missing_ok=True)
                    raise _CorruptBundleError(
                        f'Sai SHA-256 goi tai ve ({streak} lan lien tiep): {actual_sha} != {expected_sha}'
                    )
                raise RuntimeError(
                    f'Sai SHA-256 goi tai ve (lan {streak}/{MAX_CONSECUTIVE_SHA_MISMATCHES}): '
                    f'{actual_sha} != {expected_sha}'
                )
            sha_fail_marker.unlink(missing_ok=True)

            client.report(state='verifying', current_version=current_version, target_version=target_version)
            safe_extract_tar_gz(bundle_path, new_release_dir)
            bundle_path.unlink(missing_ok=True)
            # Truoc self-test: self-test kiem SHA tung file tren dung bo cuc se chay that.
            dedupe_release_files(new_release_dir, releases_dir)
            staging_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(extracted_marker, expected_sha)
            extracted_ok = True

        _run_self_test(new_release_dir, self_test_python=self_test_python)
        selftest_fail_marker.unlink(missing_ok=True)
        staging_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(verified_marker, expected_sha)
    except Exception as error:  # noqa: BLE001
        bundle_path.unlink(missing_ok=True)
        verified_marker.unlink(missing_ok=True)
        report_msg = str(error)

        if isinstance(error, _CorruptBundleError):
            extracted_marker.unlink(missing_ok=True)
            selftest_fail_marker.unlink(missing_ok=True)
            shutil.rmtree(new_release_dir, ignore_errors=True)
            if expected_sha:
                try:
                    staging_dir.mkdir(parents=True, exist_ok=True)
                    _atomic_write_text(failed_marker, expected_sha)
                except OSError:
                    pass
        elif extracted_ok:
            st_streak = _record_failure_streak(selftest_fail_marker, expected_sha) if expected_sha else 1
            if expected_sha and st_streak >= MAX_CONSECUTIVE_SELFTEST_FAILURES:
                selftest_fail_marker.unlink(missing_ok=True)
                extracted_marker.unlink(missing_ok=True)
                shutil.rmtree(new_release_dir, ignore_errors=True)
                try:
                    staging_dir.mkdir(parents=True, exist_ok=True)
                    _atomic_write_text(failed_marker, expected_sha)
                except OSError:
                    pass
                report_msg = f'Self-test loi {st_streak} chu ky lien tiep (da cach ly): {error}'
            else:
                report_msg = f'{error} (thu lai {st_streak}/{MAX_CONSECUTIVE_SELFTEST_FAILURES})'
        else:
            extracted_marker.unlink(missing_ok=True)
            shutil.rmtree(new_release_dir, ignore_errors=True)

        print(f'[OTA] Loi tai/kiem tra v{target_version}: {report_msg}', file=sys.stderr)
        client.report(
            state='failed',
            current_version=current_version,
            target_version=target_version,
            last_error=report_msg,
        )
        return 1

    # Idle gate: khong doi model giua luc me dem dang chay.
    if _is_batch_running(batch_lock_file, max_age_seconds=batch_lock_max_age_seconds):
        print(f'[OTA] May dang chay me ({batch_lock_file} ton tai). Hoan chuyen ban v{target_version}.')
        client.report(state='idle', current_version=current_version, target_version=target_version)
        _write_outcome(models_dir, 'deferred', target_version)
        return 0

    # Kiem tra lai sat thoi diem chuyen de giam cua so TOCTOU (va giu khoa dong bo neu co).
    gate_handle = None
    try:
        if batch_lock_file is not None and os.name != 'nt' and batch_lock_file.parent.is_dir():
            gate_path = batch_lock_file.with_name(f'{batch_lock_file.name}.ota-gate')
            gate_handle = gate_path.open('a+b')
            try:
                fcntl.flock(gate_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f'[OTA] May dang giu khoa me dem. Hoan chuyen ban v{target_version}.')
                client.report(state='idle', current_version=current_version, target_version=target_version)
                _write_outcome(models_dir, 'deferred', target_version)
                return 0
            if _is_batch_running(batch_lock_file, max_age_seconds=batch_lock_max_age_seconds):
                print(f'[OTA] May vua bat dau me dem. Hoan chuyen ban v{target_version}.')
                client.report(state='idle', current_version=current_version, target_version=target_version)
                _write_outcome(models_dir, 'deferred', target_version)
                return 0

        old_target = switch_release(models_dir, new_release_dir)
        # OTA_AI_SERVICE de trong: chuong trinh may dem (hardware-pi4) tu nap lai model sau khi
        # goi OTA qua /api/update_model, nen khong restart service nao.
        if use_systemd and service_name.strip():
            ok, err_msg = restart_and_check_service(service_name, health_wait_seconds)
            if not ok:
                print(f'[OTA] Service loi sau khi doi sang v{target_version}: {err_msg}', file=sys.stderr)
                if old_target is not None and old_target.is_dir():
                    rollback_release(models_dir, old_target)
                    rb_ok, rb_err = restart_and_check_service(service_name, health_wait_seconds)
                    if rb_ok:
                        report_state = 'rolled_back'
                        report_error = err_msg
                    else:
                        old_ver = current_version or old_target.name.removeprefix('v')
                        report_state = 'failed'
                        report_error = (
                            f'Ban moi v{target_version} loi ({err_msg}); '
                            f'rollback ve v{old_ver} cung that bai ({rb_err})'
                        )
                else:
                    # Ban cai dat dau tien chua co old_target: xoa con tro current va cach ly SHA loi.
                    _clear_current_release(models_dir)
                    report_state = 'failed'
                    report_error = err_msg

                extracted_marker.unlink(missing_ok=True)
                verified_marker.unlink(missing_ok=True)
                selftest_fail_marker.unlink(missing_ok=True)
                if old_target is None or old_target.resolve() != new_release_dir.resolve():
                    shutil.rmtree(new_release_dir, ignore_errors=True)
                if expected_sha:
                    staging_dir.mkdir(parents=True, exist_ok=True)
                    _atomic_write_text(failed_marker, expected_sha)
                client.report(
                    state=report_state,
                    current_version=current_version if report_state == 'rolled_back' else None,
                    target_version=target_version,
                    last_error=report_error,
                )
                return 1
    finally:
        if gate_handle is not None:
            try:
                fcntl.flock(gate_handle.fileno(), fcntl.LOCK_UN)
            finally:
                gate_handle.close()

    shutil.rmtree(staging_dir, ignore_errors=True)
    protected = {new_release_dir.resolve()}
    if old_target is not None:
        protected.add(old_target.resolve())
    prune_old_releases(models_dir, keep=keep_releases, protected=protected)

    client.report(state='applied', current_version=target_version, target_version=target_version)
    print(f'[OTA] Da cap nhat thanh cong sang v{target_version}!')
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Raspberry Pi OTA Model Updater')
    parser.add_argument('--server-url', default=os.environ.get('OTA_SERVER_URL', 'http://127.0.0.1:8000'))
    parser.add_argument('--api-key', default=os.environ.get('OTA_MACHINE_API_KEY', ''))
    parser.add_argument(
        '--models-dir',
        type=Path,
        default=Path(os.environ.get('OTA_MODELS_DIR', '/opt/pill-counter/models')),
    )
    parser.add_argument(
        '--batch-lock-file',
        type=Path,
        default=Path(os.environ['OTA_BATCH_LOCK_FILE']) if os.environ.get('OTA_BATCH_LOCK_FILE') else None,
    )
    parser.add_argument('--service-name', default=os.environ.get('OTA_AI_SERVICE', 'pill-ai.service'))
    parser.add_argument(
        '--self-test-python',
        default=os.environ.get('OTA_SELF_TEST_PYTHON', ''),
        help='Duong dan python dung cho self_test.py (mac dinh dung sys.executable hoac venv co onnxruntime)',
    )
    parser.add_argument(
        '--batch-lock-max-age',
        type=float,
        default=float(os.environ.get('OTA_BATCH_LOCK_MAX_AGE_SECONDS', str(DEFAULT_BATCH_LOCK_MAX_AGE_SECONDS))),
        help='Thoi gian toi da (giay) giu tep khoa khong co PID truoc khi coi la mo coi (mac dinh 14400s = 4 gio)',
    )
    parser.add_argument(
        '--clear-failed',
        action='store_true',
        help='Xoa cac tep cach ly staging/*.failed de thu tai/ap dung lai thu cong',
    )
    parser.add_argument(
        '--lock-wait',
        type=float,
        default=DEFAULT_CLEAR_LOCK_WAIT_SECONDS,
        help='Thoi gian cho khoa .ota.lock (giay) khi chay --clear-failed (mac dinh 10s)',
    )
    parser.add_argument('--no-systemd', action='store_true', help='Bo qua systemctl (dung khi test tren PC)')
    parser.add_argument('--health-wait', type=float, default=10.0)
    parser.add_argument('--keep-releases', type=int, default=3)
    parser.add_argument('--poll-seconds', type=int, default=120)
    parser.add_argument('--once', action='store_true', help='Chi chay 1 chu ky roi thoat')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.clear_failed:
        try:
            removed = clear_failed_markers(args.models_dir, lock_wait_seconds=args.lock_wait)
        except RuntimeError as error:
            print(f'[OTA] {error}', file=sys.stderr)
            return 1
        print(f'[OTA] Da xoa {len(removed)} tep cach ly (.failed) trong {args.models_dir / "staging"}.')
        if not args.once:
            return 0

    if not args.api_key:
        print('Thieu API key (truyen --api-key hoac bien OTA_MACHINE_API_KEY).', file=sys.stderr)
        return 2

    client = OtaClient(server_url=args.server_url, api_key=args.api_key)
    self_test_python = args.self_test_python.strip() or None
    if args.once:
        return run_once(
            client=client,
            models_dir=args.models_dir,
            batch_lock_file=args.batch_lock_file,
            service_name=args.service_name,
            use_systemd=not args.no_systemd,
            health_wait_seconds=args.health_wait,
            keep_releases=args.keep_releases,
            self_test_python=self_test_python,
            batch_lock_max_age_seconds=args.batch_lock_max_age,
        )

    while True:
        try:
            run_once(
                client=client,
                models_dir=args.models_dir,
                batch_lock_file=args.batch_lock_file,
                service_name=args.service_name,
                use_systemd=not args.no_systemd,
                health_wait_seconds=args.health_wait,
                keep_releases=args.keep_releases,
                self_test_python=self_test_python,
                batch_lock_max_age_seconds=args.batch_lock_max_age,
            )
        except Exception as error:  # noqa: BLE001
            print(f'[OTA] Loi chu ky kiem tra: {error}', file=sys.stderr)
        time.sleep(max(args.poll_seconds, 10))


if __name__ == '__main__':
    raise SystemExit(main())
