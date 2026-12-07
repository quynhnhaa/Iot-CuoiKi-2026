"""Kiem thu GPU Training Worker (model/scripts/train_worker.py)."""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import zipfile


def _load_worker_module(module_name: str = 'train_worker_under_test'):
    repo_root = Path(__file__).resolve().parents[3]
    worker_spec = importlib.util.spec_from_file_location(
        module_name,
        repo_root / 'model' / 'scripts' / 'train_worker.py',
    )
    assert worker_spec and worker_spec.loader
    worker_mod = importlib.util.module_from_spec(worker_spec)
    worker_spec.loader.exec_module(worker_mod)
    return worker_mod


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


def test_worker_fails_fast_when_smoke_tests_missing(tmp_path):
    worker_mod = _load_worker_module('train_worker_missing_smoke')

    class _StubClient:
        def __init__(self) -> None:
            self.failed_log: str | None = None
            self.completed = False

        def claim_next(self):
            return {
                'id': 7,
                'target_version': '7.0.0',
                'note': 'test',
                'dataset_url': '/api/training-jobs/7/dataset.zip',
                'complete_url': '/api/training-jobs/7/complete',
                'fail_url': '/api/training-jobs/7/fail',
                'targets': [{'code': '64'}],
            }

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, *_args, **_kwargs):
            self.completed = True
            return {}

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_log = log

    stub = _StubClient()
    fake_train_script = tmp_path / 'fake_train.py'
    fake_train_script.write_text(
        'import json, os, pathlib\n'
        'exp = pathlib.Path(os.environ["EXPORT_DIR"])\n'
        '(exp / "recognition.onnx").write_bytes(b"w")\n'
        '(exp / "evaluation.json").write_text(json.dumps({"recognition": {}}), encoding="utf-8")\n',
        encoding='utf-8',
    )
    worker_mod.process_one_job(
        client=stub,
        work_root=tmp_path / 'worker_jobs',
        demo=False,
        train_cmd=f'"{sys.executable}" "{fake_train_script}"',
    )
    assert stub.completed is False
    assert stub.failed_log is not None
    assert 'smoke_tests.json' in stub.failed_log


def test_worker_uses_config_class_names_and_rejects_missing_job_labels(tmp_path):
    worker_mod = _load_worker_module('train_worker_labels')

    # 1. Uu tien config.json['recognition']['class_names'] cho supported_targets
    class _CaptureClient:
        def __init__(self) -> None:
            self.uploaded_bundle_bytes: bytes | None = None
            self.failed_log: str | None = None

        def claim_next(self):
            return {
                'id': 88,
                'target_version': '8.3.0',
                'note': 'label alignment test',
                'dataset_url': '/api/training-jobs/88/dataset.zip',
                'complete_url': '/api/training-jobs/88/complete',
                'fail_url': '/api/training-jobs/88/fail',
                'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
            }

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, _url: str, bundle_path: Path, _log: str):
            self.uploaded_bundle_bytes = bundle_path.read_bytes()
            return {}

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_log = log

    cap_client = _CaptureClient()
    fake_export = tmp_path / 'fake_export_labels.py'
    fake_export.write_text(
        'import json, os, pathlib\n'
        'exp = pathlib.Path(os.environ["EXPORT_DIR"])\n'
        '(exp / "recognition.onnx").write_bytes(b"rec")\n'
        '(exp / "smoke").mkdir(exist_ok=True)\n'
        '(exp / "smoke" / "s0.npy").write_bytes(b"npy")\n'
        '(exp / "config.json").write_text(json.dumps({"recognition": {"file": "recognition.onnx", "class_names": ["64", "91"]}}), encoding="utf-8")\n'
        '(exp / "evaluation.json").write_text(json.dumps({"recognition": {"accuracy": 0.98, "macro_f1": 0.98, "per_class_f1": {"64": 0.98, "91": 0.98}}}), encoding="utf-8")\n'
        '(exp / "smoke_tests.json").write_text(json.dumps([{"model": "recognition.onnx", "input": "smoke/s0.npy", "expected_shape": [1, 2], "expected_class_index": 0}]), encoding="utf-8")\n',
        encoding='utf-8',
    )
    worker_mod.process_one_job(
        client=cap_client,
        work_root=tmp_path / 'worker_labels',
        demo=False,
        train_cmd=f'"{sys.executable}" "{fake_export}"',
    )
    assert cap_client.failed_log is None
    assert cap_client.uploaded_bundle_bytes is not None
    with tarfile.open(fileobj=io.BytesIO(cap_client.uploaded_bundle_bytes), mode='r:gz') as arc:
        manifest_member = arc.extractfile('manifest.json')
        assert manifest_member is not None
        packaged_manifest = json.loads(manifest_member.read().decode('utf-8'))
    assert packaged_manifest['supported_targets'] == ['64', '91']

    # 2. Tu choi khi config.json['recognition']['class_names'] thieu nhan cua job (vd '120')
    class _StaleClassOrderClient(_CaptureClient):
        def claim_next(self):
            return {
                'id': 120,
                'target_version': '10.0.0',
                'note': 'them thuoc 120',
                'dataset_url': '/api/training-jobs/120/dataset.zip',
                'complete_url': '/api/training-jobs/120/complete',
                'fail_url': '/api/training-jobs/120/fail',
                'targets': [
                    {'code': 'MC-064', 'recognition_label': '64'},
                    {'code': 'MC-120', 'recognition_label': '120'},
                ],
            }

    stale_client = _StaleClassOrderClient()
    worker_mod.process_one_job(
        client=stale_client,
        work_root=tmp_path / 'worker_stale_labels',
        demo=False,
        train_cmd=f'"{sys.executable}" "{fake_export}"',
    )
    assert stale_client.uploaded_bundle_bytes is None
    assert stale_client.failed_log is not None
    assert '120' in stale_client.failed_log


def test_worker_reads_utf8_output_and_kills_process_tree_on_timeout(tmp_path):
    worker_mod = _load_worker_module('train_worker_timeout')

    assert worker_mod.DEFAULT_TRAIN_TIMEOUT_SECONDS >= 4 * 3600

    class _StubClient:
        def __init__(self) -> None:
            self.failed_log: str | None = None
            self.completed_log: str | None = None

        def claim_next(self):
            return {
                'id': 91,
                'target_version': '9.1.0',
                'note': 'utf8 & timeout test',
                'dataset_url': '/api/training-jobs/91/dataset.zip',
                'complete_url': '/api/training-jobs/91/complete',
                'fail_url': '/api/training-jobs/91/fail',
                'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
            }

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, _url: str, _bundle_path: Path, log: str):
            self.completed_log = log
            return {}

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_log = log

    utf8_script = tmp_path / 'utf8_train.py'
    utf8_script.write_text(
        'import json, os, pathlib, sys\n'
        'sys.stdout.buffer.write("Đã hoàn tất huấn luyện mô hình đếm thuốc\\n".encode("utf-8"))\n'
        'exp = pathlib.Path(os.environ["EXPORT_DIR"])\n'
        '(exp / "recognition.onnx").write_bytes(b"rec")\n'
        '(exp / "smoke").mkdir(exist_ok=True)\n'
        '(exp / "smoke" / "s0.npy").write_bytes(b"npy")\n'
        '(exp / "config.json").write_text(json.dumps({"recognition": {"file": "recognition.onnx", "class_names": ["64"]}}), encoding="utf-8")\n'
        '(exp / "evaluation.json").write_text(json.dumps({"recognition": {"accuracy": 0.99, "macro_f1": 0.99, "per_class_f1": {"64": 0.99}}}), encoding="utf-8")\n'
        '(exp / "smoke_tests.json").write_text(json.dumps([{"model": "recognition.onnx", "input": "smoke/s0.npy", "expected_shape": [1, 1], "expected_class_index": 0}]), encoding="utf-8")\n',
        encoding='utf-8',
    )
    stub_utf8 = _StubClient()
    worker_mod.process_one_job(
        client=stub_utf8,
        work_root=tmp_path / 'worker_utf8',
        demo=False,
        train_cmd=f'"{sys.executable}" "{utf8_script}"',
    )
    assert stub_utf8.failed_log is None
    assert stub_utf8.completed_log is not None
    assert 'Đã hoàn tất huấn luyện mô hình đếm thuốc' in stub_utf8.completed_log

    grandchild_pid_file = tmp_path / 'grandchild.pid'
    grandchild_script = tmp_path / 'grandchild_gpu.py'
    grandchild_script.write_text(
        'import os, pathlib, sys, time\n'
        f'pathlib.Path({str(grandchild_pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")\n'
        'sys.stdout.write("holding-gpu-and-pipe\\n")\n'
        'sys.stdout.flush()\n'
        'time.sleep(8)\n',
        encoding='utf-8',
    )
    hang_script = tmp_path / 'hang_train_bridge.py'
    nested_shell_cmd = f'"{sys.executable}" "{grandchild_script}"'
    hang_script.write_text(
        'import subprocess\n'
        f'subprocess.run({nested_shell_cmd!r}, shell=True, check=False)\n',
        encoding='utf-8',
    )
    stub_hang = _StubClient()
    t0 = time.monotonic()
    alive_after_timeout = False
    spawned_pid = 0
    try:
        worker_mod.process_one_job(
            client=stub_hang,
            work_root=tmp_path / 'worker_hang',
            demo=False,
            train_cmd=f'"{sys.executable}" "{hang_script}"',
            train_timeout_seconds=0.8,
        )
        elapsed = time.monotonic() - t0
        assert grandchild_pid_file.is_file(), 'Grandchild process should have started before timeout'
        spawned_pid = int(grandchild_pid_file.read_text(encoding='utf-8').strip())
        time.sleep(0.15)
        alive_after_timeout = _is_pid_alive(spawned_pid)
    finally:
        if spawned_pid > 0 and _is_pid_alive(spawned_pid):
            if os.name == 'nt':
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(spawned_pid)], capture_output=True, check=False)
            else:
                try:
                    os.kill(spawned_pid, 9)
                except OSError:
                    pass

    assert stub_hang.completed_log is None
    assert stub_hang.failed_log is not None
    assert 'qua thoi gian' in stub_hang.failed_log or 'timeout' in stub_hang.failed_log.lower()
    assert elapsed < 5.0
    assert alive_after_timeout is False, f'Tien trinh chau (PID={spawned_pid}) van con song sau khi timeout!'


def test_worker_stops_process_tree_on_server_cancel_and_preserves_chunked_stdout(tmp_path):
    worker_mod = _load_worker_module('train_worker_cancel')

    class _CancelAwareClient:
        def __init__(self, status_fn) -> None:
            self._status_fn = status_fn
            self.status_polls = 0
            self.completed_log: str | None = None
            self.failed_log: str | None = None

        def claim_next(self):
            return {
                'id': 150,
                'target_version': '11.0.0',
                'note': 'cancel test',
                'dataset_url': '/api/training-jobs/150/dataset.zip',
                'status_url': '/api/training-jobs/150/status',
                'complete_url': '/api/training-jobs/150/complete',
                'fail_url': '/api/training-jobs/150/fail',
                'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
            }

        def get_job_status(self, _status_url: str) -> str | None:
            self.status_polls += 1
            return self._status_fn(self.status_polls)

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, _url: str, _bundle_path: Path, log: str):
            self.completed_log = log
            return {}

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_log = log

    chunked_script = tmp_path / 'chunked_train.py'
    chunked_script.write_text(
        'import json, os, pathlib, sys, time\n'
        'sys.stdout.buffer.write("Bước 1: khởi tạo huấn luyện\\n".encode("utf-8"))\n'
        'sys.stdout.flush()\n'
        'time.sleep(0.35)\n'
        'sys.stdout.buffer.write("Bước 2: xuất ONNX thành công\\n".encode("utf-8"))\n'
        'sys.stdout.flush()\n'
        'exp = pathlib.Path(os.environ["EXPORT_DIR"])\n'
        '(exp / "recognition.onnx").write_bytes(b"rec")\n'
        '(exp / "smoke").mkdir(exist_ok=True)\n'
        '(exp / "smoke" / "s0.npy").write_bytes(b"npy")\n'
        '(exp / "config.json").write_text(json.dumps({"recognition": {"file": "recognition.onnx", "class_names": ["64"]}}), encoding="utf-8")\n'
        '(exp / "evaluation.json").write_text(json.dumps({"recognition": {"accuracy": 0.99, "macro_f1": 0.99, "per_class_f1": {"64": 0.99}}}), encoding="utf-8")\n'
        '(exp / "smoke_tests.json").write_text(json.dumps([{"model": "recognition.onnx", "input": "smoke/s0.npy", "expected_shape": [1, 1], "expected_class_index": 0}]), encoding="utf-8")\n',
        encoding='utf-8',
    )
    ok_client = _CancelAwareClient(lambda poll_idx: None if poll_idx == 1 else 'running')
    worker_mod.process_one_job(
        client=ok_client,
        work_root=tmp_path / 'worker_chunked_ok',
        demo=False,
        train_cmd=f'"{sys.executable}" "{chunked_script}"',
        train_timeout_seconds=30.0,
        cancel_poll_seconds=0.12,
    )
    assert ok_client.status_polls >= 1
    assert ok_client.failed_log is None
    assert ok_client.completed_log is not None
    assert 'Bước 1: khởi tạo huấn luyện' in ok_client.completed_log
    assert 'Bước 2: xuất ONNX thành công' in ok_client.completed_log

    grandchild_pid_file = tmp_path / 'cancel_grandchild.pid'
    grandchild_script = tmp_path / 'cancel_grandchild_gpu.py'
    grandchild_script.write_text(
        'import os, pathlib, sys, time\n'
        f'pathlib.Path({str(grandchild_pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")\n'
        'sys.stdout.write("training-on-gpu\\n")\n'
        'sys.stdout.flush()\n'
        'time.sleep(10)\n',
        encoding='utf-8',
    )
    bridge_script = tmp_path / 'cancel_bridge.py'
    nested_cmd = f'"{sys.executable}" "{grandchild_script}"'
    bridge_script.write_text(
        'import subprocess\n'
        f'subprocess.run({nested_cmd!r}, shell=True, check=False)\n',
        encoding='utf-8',
    )

    cancel_client = _CancelAwareClient(
        lambda _poll_idx: 'cancelled' if grandchild_pid_file.is_file() else 'running'
    )
    t0 = time.monotonic()
    spawned_pid = 0
    alive_after_cancel = False
    try:
        worked = worker_mod.process_one_job(
            client=cancel_client,
            work_root=tmp_path / 'worker_cancelled',
            demo=False,
            train_cmd=f'"{sys.executable}" "{bridge_script}"',
            train_timeout_seconds=60.0,
            cancel_poll_seconds=0.15,
        )
        elapsed = time.monotonic() - t0
        assert worked is True
        assert grandchild_pid_file.is_file()
        spawned_pid = int(grandchild_pid_file.read_text(encoding='utf-8').strip())
        time.sleep(0.15)
        alive_after_cancel = _is_pid_alive(spawned_pid)
    finally:
        if spawned_pid > 0 and _is_pid_alive(spawned_pid):
            if os.name == 'nt':
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(spawned_pid)], capture_output=True, check=False)
            else:
                try:
                    os.kill(spawned_pid, 9)
                except OSError:
                    pass

    assert elapsed < 5.0
    assert alive_after_cancel is False
    assert cancel_client.completed_log is None
    assert cancel_client.failed_log is None


def test_worker_keeps_traceback_tail_and_handles_done_status_after_network_blip(tmp_path, capsys):
    worker_mod = _load_worker_module('train_worker_done_and_tail')

    # 1. fail_job giu phan duoi log[-3900:]
    sent_bodies: list[bytes] = []

    class _DummyResp:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _DummyOpener:
        def open(self, req, timeout=None):  # noqa: ARG002
            sent_bodies.append(req.data)
            return _DummyResp()

    real_client = worker_mod.TrainingWorkerClient('http://127.0.0.1:8000', 'key-123')
    real_client._opener = _DummyOpener()
    long_traceback = ('Header line\n' * 500) + 'ValueError: FINAL_ROOT_CAUSE_LINE'
    real_client.fail_job('/api/training-jobs/1/fail', long_traceback)
    sent_payload = json.loads(sent_bodies[0].decode('utf-8'))
    assert len(sent_payload['log']) <= 3900
    assert sent_payload['log'].endswith('ValueError: FINAL_ROOT_CAUSE_LINE')

    # 2. complete_job thanh cong tren server (status='done') nhung ket noi dut truoc HTTP 200 -> khong fail/khong bao huy
    class _DoneAfterNetBlipClient:
        def __init__(self) -> None:
            self.status_value = 'running'
            self.failed_log: str | None = None

        def claim_next(self):
            return {
                'id': 201,
                'target_version': '12.0.0',
                'note': 'network blip on complete',
                'dataset_url': '/api/training-jobs/201/dataset.zip',
                'status_url': '/api/training-jobs/201/status',
                'complete_url': '/api/training-jobs/201/complete',
                'fail_url': '/api/training-jobs/201/fail',
                'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
            }

        def get_job_status(self, _url: str) -> str | None:
            return self.status_value

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, _url: str, _bundle_path: Path, _log: str):
            self.status_value = 'done'
            raise TimeoutError('Connection reset after server committed DONE')

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_log = log

    blip_client = _DoneAfterNetBlipClient()
    work_done = tmp_path / 'work_done_blip'
    capsys.readouterr()
    worker_mod.process_one_job(
        client=blip_client,
        work_root=work_done,
        demo=True,
        train_cmd=None,
    )
    out = capsys.readouterr().out
    assert blip_client.failed_log is None
    assert 'da bi huy' not in out.lower()
    assert 'done' in out.lower() or 'hoan tat' in out.lower()
    assert not (work_done / 'job_201_v12.0.0').exists()


def test_worker_prunes_only_finished_failed_dirs_sparing_active_peer_worker_job(tmp_path):
    worker_mod = _load_worker_module('train_worker_safe_prune')

    heavy_log_script = tmp_path / 'heavy_stdout.py'
    heavy_log_script.write_text(
        'import json, os, pathlib, sys\n'
        'for i in range(2000):\n'
        '    sys.stdout.write(f"progress-line-{i:04d}-" + ("x" * 40) + "\\n")\n'
        'sys.stdout.write("TAIL_MARKER_SUCCESS\\n")\n'
        'sys.stdout.flush()\n'
        'exp = pathlib.Path(os.environ["EXPORT_DIR"])\n'
        '(exp / "recognition.onnx").write_bytes(b"rec")\n'
        '(exp / "smoke").mkdir(exist_ok=True)\n'
        '(exp / "smoke" / "s0.npy").write_bytes(b"npy")\n'
        '(exp / "config.json").write_text(json.dumps({"recognition": {"file": "recognition.onnx", "class_names": ["64"]}}), encoding="utf-8")\n'
        '(exp / "evaluation.json").write_text(json.dumps({"recognition": {"accuracy": 0.99, "macro_f1": 0.99, "per_class_f1": {"64": 0.99}}}), encoding="utf-8")\n'
        '(exp / "smoke_tests.json").write_text(json.dumps([{"model": "recognition.onnx", "input": "smoke/s0.npy", "expected_shape": [1, 1], "expected_class_index": 0}]), encoding="utf-8")\n',
        encoding='utf-8',
    )

    class _SeqClient:
        def __init__(self, jobs: list[dict]) -> None:
            self._jobs = list(jobs)
            self.completed_logs: list[str] = []
            self.failed_logs: list[str] = []

        def claim_next(self):
            return self._jobs.pop(0) if self._jobs else None

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, _url: str, _bundle_path: Path, log: str):
            self.completed_logs.append(log)
            return {}

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_logs.append(log)

    work_cleanup = tmp_path / 'shared_work_root'
    # Gia lap 1 worker GPU thu 2 dang chay job lau (mtime rat cu = cach day 3 gio, CHUA co tep danh dau ket thuc)
    active_peer_dir = work_cleanup / 'job_50_v1.0.0'
    active_peer_dir.mkdir(parents=True)
    active_checkpoint = active_peer_dir / 'live_checkpoint.pt'
    active_checkpoint.write_bytes(b'in-progress-gpu-weights')
    old_mtime = time.time() - 3 * 3600
    os.utime(active_peer_dir, (old_mtime, old_mtime))

    seq_client = _SeqClient(
        [
            {
                'id': 300,
                'target_version': '13.0.0',
                'note': 'ok',
                'dataset_url': '/api/training-jobs/300/dataset.zip',
                'complete_url': '/api/training-jobs/300/complete',
                'fail_url': '/api/training-jobs/300/fail',
                'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
            },
            *[
                {
                    'id': 301 + idx,
                    'target_version': f'13.0.{idx + 1}',
                    'note': 'fail',
                    'dataset_url': f'/api/training-jobs/{301 + idx}/dataset.zip',
                    'complete_url': f'/api/training-jobs/{301 + idx}/complete',
                    'fail_url': f'/api/training-jobs/{301 + idx}/fail',
                    'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
                }
                for idx in range(4)
            ],
        ]
    )
    worker_mod.process_one_job(
        client=seq_client,
        work_root=work_cleanup,
        demo=False,
        train_cmd=f'"{sys.executable}" "{heavy_log_script}"',
        keep_failed_jobs=2,
    )
    assert len(seq_client.completed_logs) == 1
    assert 'TAIL_MARKER_SUCCESS' in seq_client.completed_logs[0]
    assert not (work_cleanup / 'job_300_v13.0.0').exists()

    fail_script = tmp_path / 'fail_tail.py'
    fail_script.write_text('import sys; sys.stderr.write("ERR_FAIL\\n"); raise SystemExit(1)\n', encoding='utf-8')
    for _ in range(4):
        worker_mod.process_one_job(
            client=seq_client,
            work_root=work_cleanup,
            demo=False,
            train_cmd=f'"{sys.executable}" "{fail_script}"',
            keep_failed_jobs=2,
        )
        time.sleep(0.02)

    # Thu muc job_50_v1.0.0 dang chay cua worker GPU #2 TUYET DOI KHONG duoc bi xoa!
    assert active_checkpoint.is_file(), 'Thu muc job dang chay o worker khac bi xoa nham khi prune!'
    remaining_dirs = sorted(p.name for p in work_cleanup.iterdir() if p.is_dir())
    assert remaining_dirs == ['job_303_v13.0.3', 'job_304_v13.0.4', 'job_50_v1.0.0']


def test_worker_sends_background_heartbeats_during_slow_upload(tmp_path):
    worker_mod = _load_worker_module('train_worker_upload_heartbeat')

    class _SlowUploadClient:
        def __init__(self) -> None:
            self.in_upload = False
            self.heartbeats_during_upload = 0
            self.completed = False

        def claim_next(self):
            return {
                'id': 401,
                'target_version': '14.0.0',
                'note': 'slow upload',
                'dataset_url': '/api/training-jobs/401/dataset.zip',
                'status_url': '/api/training-jobs/401/status',
                'complete_url': '/api/training-jobs/401/complete',
                'fail_url': '/api/training-jobs/401/fail',
                'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
            }

        def get_job_status(self, _url: str) -> str | None:
            if self.in_upload:
                self.heartbeats_during_upload += 1
            return 'running'

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, _url: str, _bundle_path: Path, _log: str):
            self.in_upload = True
            try:
                time.sleep(0.42)
            finally:
                self.in_upload = False
            self.completed = True
            return {}

        def fail_job(self, _url: str, log: str) -> None:
            raise AssertionError(f'Unexpected fail_job: {log}')

    slow_client = _SlowUploadClient()
    worker_mod.process_one_job(
        client=slow_client,
        work_root=tmp_path / 'work_slow_upload',
        demo=True,
        train_cmd=None,
        heartbeat_seconds=0.10,
    )
    assert slow_client.completed is True
    assert slow_client.heartbeats_during_upload >= 2, (
        f'Can gui nhip tim /status dinh ky trong luc upload goi lon, nhung chi thay {slow_client.heartbeats_during_upload}'
    )
