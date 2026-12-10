"""Model OTA của máy đếm: đọc bản đang dùng, cập nhật khi web gọi, khoá mẻ cho OTA. Không cần Pi:

    cd hardware-pi4 && python -m pytest tests
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import model_update  # noqa: E402


def _ota_updater():
    spec = importlib.util.spec_from_file_location('ota_updater_for_pi', HERE.parent / 'device' / 'ota_updater.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _release(models: Path, version: str) -> Path:
    folder = models / 'releases' / f'v{version}'
    folder.mkdir(parents=True)
    (folder / 'manifest.json').write_text(json.dumps({'version': version}))
    (folder / 'runtime-config.json').write_text('{}')
    return folder


def _point_current(models: Path, version: str) -> None:
    link = models / 'current'
    if link.is_symlink():
        link.unlink()
    link.symlink_to(Path('releases') / f'v{version}')


def test_model_paths_prefers_ota_current_and_falls_back_to_hand_copied_bundle(tmp_path):
    pill_dir = tmp_path / 'hf-pill'
    models = tmp_path / 'models'
    bundle, config, version = model_update.model_paths(str(pill_dir), str(models))
    assert (bundle, config, version) == (str(pill_dir / 'bundle'), str(pill_dir / 'runtime-config.json'), None)

    _release(models, '2.0.0')
    _point_current(models, '2.0.0')
    bundle, config, version = model_update.model_paths(str(pill_dir), str(models))
    assert bundle == str((models / 'releases/v2.0.0').resolve())
    assert config == str(models / 'current' / 'runtime-config.json')
    assert version == '2.0.0'


def _switch_script(tmp_path: Path, models: Path, version: str | None, code: int = 0) -> str:
    """Lệnh giả thay cho `systemctl start pill-ota.service`: đổi current (nếu có) rồi thoát với mã code."""
    script = tmp_path / 'fake_ota.py'
    body = ['import os, sys, pathlib', f'm = pathlib.Path({str(models)!r})']
    if version:
        body += [f"(m / 'current').unlink(missing_ok=True)",
                 f"(m / 'current').symlink_to(pathlib.Path('releases') / 'v{version}')"]
    body += ["print('loi gia', file=sys.stderr)" if code else 'pass', f'sys.exit({code})']
    script.write_text('\n'.join(body))
    return f'{sys.executable} {script}'


def _wait(updater):
    updater._thread.join(10)
    assert not updater.updating


def test_update_switches_and_reloads_model(tmp_path):
    models = tmp_path / 'models'
    _release(models, '2.0.0')
    _release(models, '2.1.0')
    _point_current(models, '2.0.0')
    reloaded = []
    updater = model_update.ModelUpdater(str(models), _switch_script(tmp_path, models, '2.1.0'))

    ok, _ = updater.start(lambda: None, lambda: reloaded.append(True))
    assert ok
    _wait(updater)
    assert reloaded == [True]
    state = updater.state()
    assert state['version'] == '2.1.0' and state['last_ok'] is True and 'v2.1.0' in state['last_msg']


def test_no_new_version_does_not_reload(tmp_path):
    models = tmp_path / 'models'
    _release(models, '2.0.0')
    _point_current(models, '2.0.0')
    reloaded = []
    updater = model_update.ModelUpdater(str(models), _switch_script(tmp_path, models, None))
    updater.start(lambda: None, lambda: reloaded.append(True))
    _wait(updater)
    assert reloaded == [] and updater.last_ok is True and 'Không có bản mới' in updater.last_msg


def test_ota_failure_keeps_model_and_reports_error(tmp_path):
    models = tmp_path / 'models'
    _release(models, '2.0.0')
    _point_current(models, '2.0.0')
    reloaded = []
    updater = model_update.ModelUpdater(str(models), _switch_script(tmp_path, models, None, code=1))
    updater.start(lambda: None, lambda: reloaded.append(True))
    _wait(updater)
    assert reloaded == [] and updater.last_ok is False and 'loi gia' in updater.last_msg


def test_refuses_while_batch_running_or_already_updating(tmp_path):
    models = tmp_path / 'models'
    updater = model_update.ModelUpdater(str(models), f'{sys.executable} -c "import time; time.sleep(1)"')
    ok, msg = updater.start(lambda: 'Máy đang chạy mẻ 5', lambda: None)
    assert not ok and msg == 'Máy đang chạy mẻ 5' and not updater.updating

    assert updater.start(lambda: None, lambda: None)[0]
    ok, msg = updater.start(lambda: None, lambda: None)
    assert not ok and 'đang cập nhật' in msg
    _wait(updater)


def test_batch_lock_is_understood_by_ota_updater(tmp_path):
    """Tệp khoá do máy đếm ghi phải làm ota_updater hoãn đổi model; xoá khoá thì OTA chạy tiếp."""
    ota = _ota_updater()
    lock_path = tmp_path / 'batch.running'
    lock = model_update.BatchLock(str(lock_path))

    lock.acquire()
    data = json.loads(lock_path.read_text())
    assert data['pid'] == os.getpid() and abs(data['started_at'] - time.time()) < 5
    assert ota._is_batch_running(lock_path) is True

    lock.release()
    assert ota._is_batch_running(lock_path) is False
    lock.release()  # gọi lại không lỗi


def test_batch_lock_left_by_dead_process_is_ignored_by_ota(tmp_path):
    """Máy đếm chết giữa mẻ (mất điện, lỗi) -> khoá mồ côi không chặn OTA mãi."""
    ota = _ota_updater()
    lock_path = tmp_path / 'batch.running'
    lock_path.write_text(json.dumps({'pid': 2 ** 22 + 12345, 'started_at': time.time()}))
    assert ota._is_batch_running(lock_path) is False


def test_batch_and_update_cannot_both_start(tmp_path):
    """Mẻ và cập nhật kiểm tra dưới cùng khoá: bên nào vào trước thì bên kia bị từ chối."""
    models = tmp_path / 'models'
    _release(models, '2.0.0')
    _point_current(models, '2.0.0')
    state = {'running': False}
    updater = model_update.ModelUpdater(str(models), _switch_script(tmp_path, models, None))

    assert updater.begin_batch(lambda: state.update(running=True))
    ok, msg = updater.start(lambda: 'đang chạy mẻ' if state['running'] else None, lambda: None)
    assert not ok and msg == 'đang chạy mẻ'

    state['running'] = False
    updater.command = f'{sys.executable} -c "import time; time.sleep(0.5)"'
    ok, _ = updater.start(lambda: None, lambda: None)
    assert ok
    assert not updater.begin_batch(lambda: state.update(running=True)) and not state['running']
    _wait(updater)
    assert updater.begin_batch(lambda: state.update(running=True))


def test_timeout_waits_for_ota_unit_and_reloads_if_it_switched(tmp_path):
    """Hết thời gian chờ: vẫn coi là đang cập nhật tới khi pill-ota.service dừng, đổi bản thì nạp lại."""
    models = tmp_path / 'models'
    _release(models, '2.0.0')
    _release(models, '2.1.0')
    _point_current(models, '2.0.0')
    marker = tmp_path / 'unit-running'
    marker.write_text('1')
    # "Unit" chạy ngầm: 0.6s sau đổi current rồi dừng. Lệnh start chỉ ngủ lâu hơn timeout.
    unit = tmp_path / 'unit.py'
    unit.write_text('\n'.join([
        'import os, pathlib, time', f'm = pathlib.Path({str(models)!r})', 'time.sleep(0.6)',
        "(m / 'current').unlink()", "(m / 'current').symlink_to(pathlib.Path('releases') / 'v2.1.0')",
        f'os.unlink({str(marker)!r})']))
    import subprocess
    subprocess.Popen([sys.executable, str(unit)])
    reloaded = []
    updater = model_update.ModelUpdater(
        str(models), f'{sys.executable} -c "import time; time.sleep(5)"', timeout=0.2,
        active_command=f'{sys.executable} -c "import os, sys; sys.exit(0 if os.path.exists({str(marker)!r}) else 3)"',
        poll_seconds=0.05, unit_wait_seconds=10)
    ok, _ = updater.start(lambda: None, lambda: reloaded.append(True))
    assert ok
    time.sleep(0.3)
    assert updater.updating, 'unit còn chạy thì chưa được coi là xong'
    updater._thread.join(10)
    assert not updater.updating and reloaded == [True]
    # Đã đổi bản xong (chỉ chậm): báo thành công, không báo lỗi quá thời gian
    assert updater.last_ok is True and 'v2.1.0' in updater.last_msg and 'chậm' in updater.last_msg


def test_timeout_without_switch_is_reported_as_failure(tmp_path):
    models = tmp_path / 'models'
    _release(models, '2.0.0')
    _point_current(models, '2.0.0')
    reloaded = []
    updater = model_update.ModelUpdater(
        str(models), f'{sys.executable} -c "import time; time.sleep(5)"', timeout=0.2,
        active_command=f'{sys.executable} -c "import sys; sys.exit(3)"', poll_seconds=0.05)
    assert updater.start(lambda: None, lambda: reloaded.append(True))[0]
    updater._thread.join(10)
    assert updater.last_ok is False and 'quá thời gian' in updater.last_msg and reloaded == []


def test_broken_ota_release_is_not_reloaded_every_frame(tmp_path):
    """Bản OTA nạp lỗi -> chương trình dùng bundle dự phòng và bỏ qua bản lỗi đó, tới khi có bản mới."""
    pill_dir = tmp_path / 'hf-pill'
    models = tmp_path / 'models'
    _release(models, '2.0.0')
    _release(models, '2.1.0')
    _point_current(models, '2.0.0')
    bad, _, _ = model_update.model_paths(str(pill_dir), str(models))
    fallback, _, version = model_update.fallback_paths(str(pill_dir))
    assert version is None and fallback == str(pill_dir / 'bundle')
    assert model_update.loaded_is_stale(fallback, str(pill_dir), str(models))
    assert not model_update.loaded_is_stale(fallback, str(pill_dir), str(models), ignore=bad)
    _point_current(models, '2.1.0')                                          # admin xuất bản bản mới
    assert model_update.loaded_is_stale(fallback, str(pill_dir), str(models), ignore=bad)


def test_loaded_is_stale_detects_current_switched_outside_the_app(tmp_path):
    pill_dir = tmp_path / 'hf-pill'
    models = tmp_path / 'models'
    assert not model_update.loaded_is_stale(None, str(pill_dir), str(models))
    loaded, _, _ = model_update.model_paths(str(pill_dir), str(models))      # bundle chép tay
    assert not model_update.loaded_is_stale(loaded, str(pill_dir), str(models))

    _release(models, '2.0.0')
    _release(models, '2.1.0')
    _point_current(models, '2.0.0')                                          # OTA lúc khởi động
    assert model_update.loaded_is_stale(loaded, str(pill_dir), str(models))
    loaded, _, _ = model_update.model_paths(str(pill_dir), str(models))
    assert not model_update.loaded_is_stale(loaded, str(pill_dir), str(models))
    _point_current(models, '2.1.0')
    assert model_update.loaded_is_stale(loaded, str(pill_dir), str(models))


def test_deferred_ota_is_reported_as_postponed_not_up_to_date(tmp_path):
    """systemctl start trả 0 cả khi OTA hoãn vì khoá mẻ: đọc last-ota.json để báo đúng là hoãn."""
    ota = _ota_updater()
    models = tmp_path / 'models'
    _release(models, '2.0.0')
    _point_current(models, '2.0.0')
    script = tmp_path / 'deferring_ota.py'
    script.write_text('\n'.join([
        'import importlib.util, pathlib',
        f"spec = importlib.util.spec_from_file_location('o', {str(HERE.parent / 'device' / 'ota_updater.py')!r})",
        'o = importlib.util.module_from_spec(spec); spec.loader.exec_module(o)',
        f"o._write_outcome(pathlib.Path({str(models)!r}), 'deferred', '2.1.0')"]))
    reloaded = []
    updater = model_update.ModelUpdater(str(models), f'{sys.executable} {script}')
    updater.start(lambda: None, lambda: reloaded.append(True))
    _wait(updater)
    assert reloaded == [] and updater.last_ok is False and 'Hoãn' in updater.last_msg

    # Tệp hoãn cũ (lần trước) không làm lần chạy sau bị báo nhầm là hoãn.
    data = json.loads((models / ota.OUTCOME_FILE_NAME).read_text())
    data['at'] -= 3600
    (models / ota.OUTCOME_FILE_NAME).write_text(json.dumps(data))
    updater.command = _switch_script(tmp_path, models, None)
    updater.start(lambda: None, lambda: None)
    _wait(updater)
    assert updater.last_ok is True and 'Không có bản mới' in updater.last_msg


def test_batch_lock_holds_ota_gate_flock_for_the_whole_batch(tmp_path):
    """ota_updater thử flock <khoá>.ota-gate ngay trước khi đổi current: phải bị chặn suốt mẻ."""
    import fcntl
    lock_path = tmp_path / 'batch.running'
    gate = str(lock_path) + '.ota-gate'
    # OTA (root) có thể đã tạo tệp gate trước với quyền chỉ đọc cho người khác.
    Path(gate).write_bytes(b'')
    os.chmod(gate, 0o444)
    lock = model_update.BatchLock(str(lock_path))
    assert lock.acquire() is True

    def try_gate():
        fd = os.open(gate, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
        finally:
            os.close(fd)

    assert try_gate() is False
    lock.release()
    assert try_gate() is True and not lock_path.exists()


def test_batch_lock_reports_failure_when_directory_is_missing(tmp_path):
    lock = model_update.BatchLock(str(tmp_path / 'khong-co' / 'batch.running'))
    assert lock.acquire() is False
    lock.release()


def _load_autocycle_start(filename):
    """Lấy riêng AutoCycle._start từ file chương trình (file đầy đủ cần flask, picamera2, GPIO)."""
    import ast
    import textwrap
    src = (Path(__file__).resolve().parent.parent / filename).read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AutoCycle")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_start")
    return textwrap.dedent(ast.get_source_segment(src, fn))


def _check_start_resets_running_when_cfg_save_fails(filename):
    updater = model_update.ModelUpdater(command="true")
    released = []

    class FakeLock:
        def acquire(self):
            released.append("acquire")
            return True

    scope = {"model_updater": updater, "batch_lock": FakeLock()}
    exec(_load_autocycle_start(filename), scope)

    class Auto:
        running = False

        def set_cfg(self, cfg):
            raise OSError(28, "No space left on device")

    auto = Auto()
    ok, msg = scope["_start"](auto, {"swing": 30}, None)
    assert ok is False
    assert "Không lưu được thông số" in msg
    assert auto.running is False        # không kẹt: mẻ sau và cập nhật model vẫn chạy được
    assert released == []               # chưa ghi tệp khoá mẻ


def test_start_resets_running_when_cfg_save_fails_stepper1():
    _check_start_resets_running_when_cfg_save_fails("stepper1_servo2_cam.py")


def test_start_resets_running_when_cfg_save_fails_stepper2():
    _check_start_resets_running_when_cfg_save_fails("stepper2_servo1_cam.py")


def _pill_analyzer_class(filename, tmp_path, predictor_cls):
    """Dựng lại PillAnalyzer (chỉ phần nạp model) từ file chương trình với module infer giả."""
    import ast
    import textwrap
    import threading
    import types
    src = (Path(__file__).resolve().parent.parent / filename).read_text(encoding="utf-8")
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "PillAnalyzer")
    names = ("_load", "_new_predictor", "ensure_loaded", "_ensure_current_locked", "_drop_locked")
    body = "\n".join(textwrap.indent(textwrap.dedent(ast.get_source_segment(src, f)), "    ")
                     for f in cls.body if isinstance(f, ast.FunctionDef) and f.name in names)
    loop = next(f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "_loop")
    first = loop.body[0]                                   # try: nạp model ... except: báo lỗi
    body += "\n    def loop_load(self):\n" + textwrap.indent(textwrap.dedent(ast.get_source_segment(src, first, padded=True)), "        ")
    pill_dir = tmp_path / "hf-pill"
    (pill_dir / "bundle").mkdir(parents=True)
    (pill_dir / "runtime-config.json").write_text("{}")
    fake = types.SimpleNamespace(use_ncnn=lambda: None, MotionGate=object,
                                 load_runtime_config=lambda p: {}, Predictor=predictor_cls)
    for name in ("infer", "infer_ncnn", "camera"):
        sys.modules[name] = fake
    models = str(tmp_path / "models")
    mu = types.SimpleNamespace(
        fallback_paths=model_update.fallback_paths,
        model_paths=lambda pd: model_update.model_paths(pd, models),
        loaded_is_stale=lambda a, b, ignore=None: model_update.loaded_is_stale(a, b, models, ignore=ignore))
    scope = {"model_update": mu, "PILL_DIR": str(pill_dir), "PILL_THREADS": 2, "sys": sys, "os": os,
             "detect_clahe": types.SimpleNamespace(install=lambda infer: None)}
    exec("class PillAnalyzer:\n" + body, scope)
    obj = scope["PillAnalyzer"]()
    obj.predictor = obj.model_dir = obj.model_version = obj.bad_model_dir = obj.error = None
    obj.on = True
    obj._closed = False
    obj.loading = False
    obj.model_lock = threading.Lock()
    return obj


def _check_manual_loop_and_batch_never_load_two_models(filename, tmp_path):
    import threading
    created = []

    class SlowPredictor:
        def __init__(self, bundle_dir, **cfg):
            created.append(bundle_dir)
            time.sleep(0.3)                                # nạp model chậm trên Pi

        def close(self):
            pass

    pill = _pill_analyzer_class(filename, tmp_path, SlowPredictor)
    manual = threading.Thread(target=pill.loop_load)       # luồng predict tay vừa bật
    manual.start()
    time.sleep(0.05)
    pill.ensure_loaded()                                   # chu trình tự động bắt đầu giữa lúc đang nạp
    manual.join(5)
    assert len(created) == 1 and pill.error is None


def test_manual_loop_and_batch_never_load_two_models_stepper1(tmp_path):
    _check_manual_loop_and_batch_never_load_two_models("stepper1_servo2_cam.py", tmp_path)


def test_manual_loop_and_batch_never_load_two_models_stepper2(tmp_path):
    _check_manual_loop_and_batch_never_load_two_models("stepper2_servo1_cam.py", tmp_path)
