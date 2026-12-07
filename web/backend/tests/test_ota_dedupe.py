"""OTA tren Pi: ban moi dung chung file trung noi dung voi ban cu bang hard link."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

UPDATER = Path(__file__).resolve().parents[3] / 'device' / 'ota_updater.py'


def _load():
    spec = importlib.util.spec_from_file_location('ota_updater_dedupe', UPDATER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _release(root: Path, version: str, files: dict[str, bytes], *, lie: dict[str, str] | None = None) -> Path:
    folder = root / f'v{version}'
    folder.mkdir(parents=True)
    hashes = {}
    for name, data in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
        hashes[name] = 'sha256:' + hashlib.sha256(data).hexdigest()
    hashes.update(lie or {})
    (folder / 'manifest.json').write_text(json.dumps({'version': version, 'files': hashes}))
    return folder


DETECTOR = b'detector' * 1000
DEFECT = b'defect' * 2000


def test_new_release_hard_links_identical_files_and_keeps_changed_ones(tmp_path):
    ota = _load()
    releases = tmp_path / 'releases'
    old = _release(releases, '1.0.0', {'det.bin': DETECTOR, 'defect.bin': DEFECT, 'rec.bin': b'rec-old'})
    new = _release(releases, '1.1.0', {'det.bin': DETECTOR, 'defect.bin': DEFECT, 'rec.bin': b'rec-new'})

    saved = ota.dedupe_release_files(new, releases)

    assert saved == len(DETECTOR) + len(DEFECT)
    assert os.path.samefile(old / 'det.bin', new / 'det.bin')
    assert os.path.samefile(old / 'defect.bin', new / 'defect.bin')
    assert not os.path.samefile(old / 'rec.bin', new / 'rec.bin')
    assert (new / 'rec.bin').read_bytes() == b'rec-new'
    assert not list(new.glob('.*link-tmp'))
    # Chay lai khong lam gi them
    assert ota.dedupe_release_files(new, releases) == 0


def test_deleting_old_release_keeps_shared_files_for_new_one(tmp_path):
    ota = _load()
    releases = tmp_path / 'releases'
    old = _release(releases, '1.0.0', {'det.bin': DETECTOR, 'rec.bin': b'a'})
    new = _release(releases, '1.1.0', {'det.bin': DETECTOR, 'rec.bin': b'b'})
    ota.dedupe_release_files(new, releases)

    shutil.rmtree(old)  # nhu prune_old_releases

    assert (new / 'det.bin').read_bytes() == DETECTOR
    assert (new / 'det.bin').stat().st_nlink == 1


def test_corrupted_old_file_is_never_linked(tmp_path):
    """Manifest ban cu noi dung SHA nhung file tren dia da hong -> khong duoc dung chung."""
    ota = _load()
    releases = tmp_path / 'releases'
    old = _release(releases, '1.0.0', {'det.bin': DETECTOR})
    (old / 'det.bin').write_bytes(b'hong' * 10)
    new = _release(releases, '1.1.0', {'det.bin': DETECTOR})

    assert ota.dedupe_release_files(new, releases) == 0
    assert (new / 'det.bin').read_bytes() == DETECTOR
    assert not os.path.samefile(old / 'det.bin', new / 'det.bin')


def test_new_manifest_lying_about_hash_is_not_linked_to_unrelated_file(tmp_path):
    """Ban moi khai SHA cua detector cu cho mot file khac: dedupe khong duoc 'sua' file do thanh detector.

    (self_test se bat loi SHA cua ban moi; dedupe chi lien ket khi file moi dung la file do.)
    """
    ota = _load()
    releases = tmp_path / 'releases'
    _release(releases, '1.0.0', {'det.bin': DETECTOR})
    det_sha = 'sha256:' + hashlib.sha256(DETECTOR).hexdigest()
    new = _release(releases, '1.1.0', {'det.bin': b'khac'}, lie={'det.bin': det_sha})

    assert ota.dedupe_release_files(new, releases) == 0
    assert (new / 'det.bin').read_bytes() == b'khac'


def test_missing_or_broken_manifest_is_ignored(tmp_path):
    ota = _load()
    releases = tmp_path / 'releases'
    old = _release(releases, '1.0.0', {'det.bin': DETECTOR})
    (old / 'manifest.json').write_text('{hong')
    new = _release(releases, '1.1.0', {'det.bin': DETECTOR})
    assert ota.dedupe_release_files(new, releases) == 0
    (new / 'manifest.json').unlink()
    assert ota.dedupe_release_files(new, releases) == 0


def test_switch_release_touches_new_release_so_prune_keeps_it(tmp_path):
    """Thu muc giai nen tu chu ky truoc (mtime cu) vua duoc dung: prune khong duoc xoa nham no."""
    ota = _load()
    models = tmp_path / 'models'
    releases = models / 'releases'
    old = _release(releases, '1.0.0', {'a.bin': b'1'})
    mid = _release(releases, '1.1.0', {'a.bin': b'2'})
    new = _release(releases, '1.2.0', {'a.bin': b'3'})
    os.utime(new, (1, 1))                      # giai nen tu lau, chua dung
    ota.switch_release(models, old)
    ota.switch_release(models, new)
    ota.prune_old_releases(models, keep=1, protected=set())
    assert new.is_dir() and not mid.exists()


def test_write_outcome_records_deferred_for_the_counter_app(tmp_path):
    ota = _load()
    ota._write_outcome(tmp_path, 'deferred', '2.1.0')
    data = json.loads((tmp_path / ota.OUTCOME_FILE_NAME).read_text())
    assert data['outcome'] == 'deferred' and data['version'] == '2.1.0' and data['at'] > 0
