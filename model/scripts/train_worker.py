"""GPU Training Worker chay tren may co GPU (vd: RTX 3060) trong cung mang LAN hoac Internet.

Luong hoat dong (khong can mo port tren may GPU):
  1. Dinh ky goi POST /api/training-jobs/claim (bang X-API-Key cua tai khoan machine).
  2. Neu co job moi -> tai dataset.zip (anh mau nguoi dung da upload tren Web) va giai nen.
  3. Chay lenh train that (--train-cmd) hoac che do --demo de test luong LAN/local.
  4. Dong goi ket qua thanh .tar.gz bang package_model_bundle.py.
  5. Gui nguoc tep .tar.gz ve POST /api/training-jobs/{id}/complete -> Web tu tao ban nhap
     trong muc "Phien ban AI (OTA)" de admin bam Xuat ban cho Raspberry Pi tai ve.

Vi du chay thu tren 1 may (hoac qua mang LAN):
    python model/scripts/train_worker.py \
        --server-url http://127.0.0.1:8000 \
        --api-key "<MACHINE_API_KEY>" \
        --demo --once
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from package_model_bundle import build_demo_files, collect_input_files, package_bundle  # noqa: E402


class TrainingWorkerClient:
    def __init__(self, server_url: str, api_key: str, timeout: float = 60.0) -> None:
        self.server_url = server_url.rstrip('/')
        self.api_key = api_key
        self.timeout = timeout

    def claim_next(self) -> dict | None:
        req = urllib.request.Request(
            f'{self.server_url}/api/training-jobs/claim',
            data=b'',
            headers={'X-API-Key': self.api_key},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            if resp.status == 204:
                return None
            return json.loads(resp.read().decode('utf-8'))

    def download_dataset(self, dataset_url: str, dest_zip: Path) -> None:
        url = dataset_url if dataset_url.startswith('http') else f'{self.server_url}{dataset_url}'
        req = urllib.request.Request(url, headers={'X-API-Key': self.api_key}, method='GET')
        dest_zip.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(req, timeout=max(self.timeout, 300.0)) as resp:
            with dest_zip.open('wb') as handle:
                shutil.copyfileobj(resp, handle)

    def complete_job(self, complete_url: str, bundle_path: Path, log: str) -> dict:
        url = complete_url if complete_url.startswith('http') else f'{self.server_url}{complete_url}'
        boundary = f'----PillWorkerBoundary{uuid.uuid4().hex}'
        body_parts: list[bytes] = []

        body_parts.append(
            f'--{boundary}\r\n'
            f'Content-Disposition: form-data; name="log"\r\n\r\n'
            f'{log}\r\n'.encode('utf-8')
        )
        file_bytes = bundle_path.read_bytes()
        body_parts.append(
            f'--{boundary}\r\n'
            f'Content-Disposition: form-data; name="file"; filename="{bundle_path.name}"\r\n'
            f'Content-Type: application/gzip\r\n\r\n'.encode('utf-8')
        )
        body_parts.append(file_bytes)
        body_parts.append(f'\r\n--{boundary}--\r\n'.encode('utf-8'))
        payload = b''.join(body_parts)

        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                'X-API-Key': self.api_key,
                'Content-Type': f'multipart/form-data; boundary={boundary}',
                'Content-Length': str(len(payload)),
            },
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=max(self.timeout, 300.0)) as resp:
            return json.loads(resp.read().decode('utf-8'))

    def fail_job(self, fail_url: str, log: str) -> None:
        url = fail_url if fail_url.startswith('http') else f'{self.server_url}{fail_url}'
        payload = json.dumps({'log': log[:3900]}).encode('utf-8')
        req = urllib.request.Request(
            url,
            data=payload,
            headers={'X-API-Key': self.api_key, 'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout):
                pass
        except Exception as error:  # noqa: BLE001
            print(f'[WORKER] Khong gui duoc bao cao loi len server: {error}', file=sys.stderr)


def process_one_job(
    *,
    client: TrainingWorkerClient,
    work_root: Path,
    demo: bool,
    train_cmd: str | None,
) -> bool:
    job = client.claim_next()
    if job is None:
        print('[WORKER] Khong co yeu cau train nao dang cho.')
        return False

    job_id = job['id']
    version = job['target_version']
    target_codes = [t['code'] for t in job.get('targets', [])]
    print(f'[WORKER] Da nhan job #{job_id}: version=v{version}, targets={target_codes}')

    job_dir = work_root / f'job_{job_id}_v{version}'
    dataset_zip = job_dir / 'dataset.zip'
    dataset_dir = job_dir / 'dataset'
    export_dir = job_dir / 'export'
    bundle_path = job_dir / f'pill-model-v{version}.tar.gz'

    try:
        client.download_dataset(job['dataset_url'], dataset_zip)
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        with zipfile.ZipFile(dataset_zip, 'r') as zf:
            zf.extractall(dataset_dir)
        manifest = json.loads((dataset_dir / 'dataset_manifest.json').read_text(encoding='utf-8'))
        image_count = len(manifest.get('images', []))
        print(f'[WORKER] Da tai {image_count} anh mau vao {dataset_dir}')

        if demo:
            files = build_demo_files(version, target_codes)
            log_text = f'Che do demo: da dong goi v{version} tu {image_count} anh mau ({", ".join(target_codes)})'
        else:
            if not train_cmd:
                raise RuntimeError('Can truyen --train-cmd hoac dung --demo de test luong.')
            export_dir.mkdir(parents=True, exist_ok=True)
            env = {
                **os.environ,
                'JOB_ID': str(job_id),
                'TARGET_VERSION': version,
                'DATASET_DIR': str(dataset_dir),
                'EXPORT_DIR': str(export_dir),
            }
            proc = subprocess.run(train_cmd, shell=True, env=env, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or f'Lenh train loi ({proc.returncode})')
            files = collect_input_files(export_dir)
            log_text = (proc.stdout.strip() or f'Train thanh cong v{version} tu {image_count} anh')[-1500:]

        info = package_bundle(
            version=version,
            files=files,
            output_path=bundle_path,
            targets=target_codes,
            notes=job.get('note') or log_text,
        )
        print(f'[WORKER] Da dong goi {bundle_path} ({info["size_bytes"]} bytes, sha256={info["sha256"][:12]}...)')
        client.complete_job(job['complete_url'], bundle_path, log_text)
        print(f'[WORKER] Da gui goi v{version} ve Web Server thanh cong!')
        return True
    except Exception as error:  # noqa: BLE001
        print(f'[WORKER] Job #{job_id} that bai: {error}', file=sys.stderr)
        client.fail_job(job['fail_url'], str(error))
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
