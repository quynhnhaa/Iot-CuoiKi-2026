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
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

SCRIPT_DIR = Path(__file__).resolve().parent
SELF_TEST_SCRIPT = SCRIPT_DIR / 'self_test.py'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class OtaClient:
    def __init__(self, server_url: str, api_key: str, timeout: float = 30.0) -> None:
        self.server_url = server_url.rstrip('/')
        self.api_key = api_key
        self.timeout = timeout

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
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise

    def download_bundle(self, download_url: str, destination: Path) -> None:
        url = download_url if download_url.startswith('http') else f'{self.server_url}{download_url}'
        req = urllib.request.Request(url, headers=self._headers(), method='GET')
        destination.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(req, timeout=max(self.timeout, 120.0)) as resp:
            with destination.open('wb') as handle:
                shutil.copyfileobj(resp, handle)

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
                'last_error': last_error,
            }
        ).encode('utf-8')
        req = urllib.request.Request(
            f'{self.server_url}/api/device/model/report',
            data=payload,
            headers=self._headers({'Content-Type': 'application/json'}),
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout):
                pass
        except Exception as error:  # noqa: BLE001
            print(f'[OTA] Khong gui duoc bao cao ({state}): {error}', file=sys.stderr)


def safe_extract_tar_gz(archive_path: Path, destination: Path) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive_path, 'r:gz') as archive:
        for member in archive.getmembers():
            normalized = member.name.lstrip('./')
            pure = PurePosixPath(normalized)
            if not normalized or normalized.startswith('/') or '..' in pure.parts:
                raise RuntimeError(f'Duong dan khong an toan trong goi: {member.name}')
            if member.issym() or member.islnk():
                raise RuntimeError(f'Khong chap nhan symlink trong goi: {member.name}')
            if member.isfile():
                target = destination / Path(*pure.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = archive.extractfile(member)
                if extracted is not None:
                    with target.open('wb') as out:
                        shutil.copyfileobj(extracted, out)


def read_current_version(models_dir: Path) -> str | None:
    current_link = models_dir / 'current'
    manifest = current_link / 'manifest.json'
    if manifest.is_file():
        return str(json.loads(manifest.read_text(encoding='utf-8')).get('version', '')).strip() or None
    pointer_file = models_dir / 'current.txt'
    if pointer_file.is_file():
        return pointer_file.read_text(encoding='utf-8').strip() or None
    return None


def _atomic_point_symlink(link_path: Path, target_dir: Path) -> None:
    """Doi symlink nguyen tu tren Linux; tren Windows (khong co quyen symlink) dung tep con tro."""
    if os.name != 'nt':
        tmp_link = link_path.with_name(f'.{link_path.name}.tmp')
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        tmp_link.symlink_to(target_dir, target_is_directory=True)
        os.replace(tmp_link, link_path)
        return

    # Windows fallback: thu symlink, neu thieu quyen thi luu duong dan vao file .txt
    try:
        if link_path.exists() or link_path.is_symlink():
            if link_path.is_symlink() or link_path.is_file():
                link_path.unlink()
            else:
                shutil.rmtree(link_path)
        link_path.symlink_to(target_dir, target_is_directory=True)
    except OSError:
        link_path.with_suffix('.txt').write_text(target_dir.name.removeprefix('v'), encoding='utf-8')


def switch_release(models_dir: Path, new_release_dir: Path) -> Path | None:
    current_link = models_dir / 'current'
    previous_link = models_dir / 'previous'
    old_target: Path | None = None

    if current_link.is_symlink():
        old_target = current_link.resolve()
        _atomic_point_symlink(previous_link, old_target)
    elif (models_dir / 'current.txt').is_file():
        old_ver = (models_dir / 'current.txt').read_text(encoding='utf-8').strip()
        candidate = models_dir / 'releases' / f'v{old_ver}'
        if candidate.is_dir():
            old_target = candidate
            (models_dir / 'previous.txt').write_text(old_ver, encoding='utf-8')

    _atomic_point_symlink(current_link, new_release_dir)
    (models_dir / 'current.txt').write_text(new_release_dir.name.removeprefix('v'), encoding='utf-8')
    return old_target


def restart_and_check_service(service_name: str, wait_seconds: float) -> tuple[bool, str]:
    restart = subprocess.run(
        ['systemctl', 'restart', service_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if restart.returncode != 0:
        return False, f'systemctl restart that bai: {restart.stderr.strip()}'

    time.sleep(wait_seconds)
    status = subprocess.run(
        ['systemctl', 'is-active', service_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode != 0 or status.stdout.strip() != 'active':
        return False, f'Service {service_name} khong hoat dong sau restart: {status.stdout.strip()}'
    return True, ''


def prune_old_releases(models_dir: Path, keep: int, protected: set[Path]) -> None:
    releases_dir = models_dir / 'releases'
    if not releases_dir.is_dir():
        return
    dirs = sorted(
        [item for item in releases_dir.iterdir() if item.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old_dir in dirs[keep:]:
        if old_dir.resolve() not in protected:
            shutil.rmtree(old_dir, ignore_errors=True)


def run_once(
    *,
    client: OtaClient,
    models_dir: Path,
    batch_lock_file: Path | None,
    service_name: str,
    use_systemd: bool,
    health_wait_seconds: float,
    keep_releases: int,
) -> int:
    models_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = models_dir / 'staging'
    releases_dir = models_dir / 'releases'
    releases_dir.mkdir(parents=True, exist_ok=True)

    current_version = read_current_version(models_dir)
    latest = client.get_latest()
    if latest is None:
        print('[OTA] Chua co phien ban nao duoc xuat ban tren server.')
        return 0

    target_version = str(latest['version'])
    if current_version == target_version:
        print(f'[OTA] Dang chay ban moi nhat v{current_version}.')
        return 0

    print(f'[OTA] Phat hien ban moi: v{target_version} (hien tai: {current_version or "chua co"})')
    client.report(state='downloading', current_version=current_version, target_version=target_version)

    bundle_path = staging_dir / f'pill-model-v{target_version}.tar.gz'
    try:
        client.download_bundle(latest['download_url'], bundle_path)
        actual_sha = sha256_file(bundle_path)
        if actual_sha != str(latest['sha256']).lower():
            raise RuntimeError(f'Sai SHA-256 goi tai ve: {actual_sha} != {latest["sha256"]}')

        client.report(state='verifying', current_version=current_version, target_version=target_version)
        new_release_dir = releases_dir / f'v{target_version}'
        safe_extract_tar_gz(bundle_path, new_release_dir)

        test_proc = subprocess.run(
            [sys.executable, str(SELF_TEST_SCRIPT), '--model-dir', str(new_release_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if test_proc.returncode != 0:
            shutil.rmtree(new_release_dir, ignore_errors=True)
            raise RuntimeError(test_proc.stderr.strip() or test_proc.stdout.strip() or 'Self-test that bai')
    except Exception as error:  # noqa: BLE001
        shutil.rmtree(staging_dir, ignore_errors=True)
        print(f'[OTA] Loi tai/kiem tra v{target_version}: {error}', file=sys.stderr)
        client.report(
            state='failed',
            current_version=current_version,
            target_version=target_version,
            last_error=str(error),
        )
        return 1

    # Idle gate: khong doi model giua luc me dem dang chay.
    if batch_lock_file is not None and batch_lock_file.exists():
        print(f'[OTA] May dang chay me ({batch_lock_file} ton tai). Hoan chuyen ban v{target_version}.')
        return 0

    old_target = switch_release(models_dir, new_release_dir)
    if use_systemd:
        ok, err_msg = restart_and_check_service(service_name, health_wait_seconds)
        if not ok:
            print(f'[OTA] Service loi sau khi doi sang v{target_version}: {err_msg}', file=sys.stderr)
            if old_target is not None and old_target.is_dir():
                switch_release(models_dir, old_target)
                subprocess.run(['systemctl', 'restart', service_name], check=False)
                client.report(
                    state='rolled_back',
                    current_version=current_version,
                    target_version=target_version,
                    last_error=err_msg,
                )
            else:
                client.report(
                    state='failed',
                    current_version=current_version,
                    target_version=target_version,
                    last_error=err_msg,
                )
            return 1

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
    parser.add_argument('--no-systemd', action='store_true', help='Bo qua systemctl (dung khi test tren PC)')
    parser.add_argument('--health-wait', type=float, default=10.0)
    parser.add_argument('--keep-releases', type=int, default=3)
    parser.add_argument('--poll-seconds', type=int, default=120)
    parser.add_argument('--once', action='store_true', help='Chi chay 1 chu ky roi thoat')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.api_key:
        print('Thieu API key (truyen --api-key hoac bien OTA_MACHINE_API_KEY).', file=sys.stderr)
        return 2

    client = OtaClient(server_url=args.server_url, api_key=args.api_key)
    if args.once:
        return run_once(
            client=client,
            models_dir=args.models_dir,
            batch_lock_file=args.batch_lock_file,
            service_name=args.service_name,
            use_systemd=not args.no_systemd,
            health_wait_seconds=args.health_wait,
            keep_releases=args.keep_releases,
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
            )
        except Exception as error:  # noqa: BLE001
            print(f'[OTA] Loi chu ky kiem tra: {error}', file=sys.stderr)
        time.sleep(max(args.poll_seconds, 10))


if __name__ == '__main__':
    raise SystemExit(main())
