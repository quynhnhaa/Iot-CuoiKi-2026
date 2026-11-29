import hashlib
import io
import json
import tarfile
import zipfile

from conftest import auth_headers, make_user

FAKE_PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32


def _make_bundle(version: str) -> bytes:
    payload = f'trained-weights-{version}'.encode('utf-8')
    manifest = {
        'schema_version': 1,
        'version': version,
        'supported_targets': ['MC-NEW'],
        'files': {'detector.stub': hashlib.sha256(payload).hexdigest()},
    }
    m_bytes = json.dumps(manifest).encode('utf-8')
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as archive:
        mi = tarfile.TarInfo('manifest.json')
        mi.size = len(m_bytes)
        archive.addfile(mi, io.BytesIO(m_bytes))
        wi = tarfile.TarInfo('detector.stub')
        wi.size = len(payload)
        archive.addfile(wi, io.BytesIO(payload))
    return buf.getvalue()


def test_training_job_end_to_end_with_gpu_worker(client, tmp_path, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'target_images_dir', tmp_path / 'target-images')
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')

    admin_hdrs = auth_headers(client, 'train-admin', 'admin')
    _, worker_key = make_user(client, 'gpu-worker-1', 'machine')
    worker_hdrs = {'X-API-Key': worker_key}

    # Chua co anh mau -> tao job bi chan 409
    assert (
        client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '2.0.0'}).status_code
        == 409
    )

    # Admin tao mau chuan kem 2 anh mau
    up = client.post(
        '/api/targets/with-images',
        headers=admin_hdrs,
        data={'code': 'MC-NEW', 'name': 'Viên mới', 'recognition_label': 'new_1'},
        files=[
            ('images', ('mat-truoc.png', FAKE_PNG, 'image/png')),
            ('images', ('mat-sau.png', FAKE_PNG, 'image/png')),
        ],
    )
    assert up.status_code == 201

    # Admin tao yeu cau train v2.0.0
    created = client.post(
        '/api/training-jobs',
        headers=admin_hdrs,
        json={'target_version': '2.0.0', 'note': 'Train them MC-NEW'},
    )
    assert created.status_code == 201
    job = created.json()
    assert job['status'] == 'pending'

    # GPU Worker claim job
    claim = client.post('/api/training-jobs/claim', headers=worker_hdrs)
    assert claim.status_code == 200
    claimed = claim.json()
    assert claimed['id'] == job['id']
    assert claimed['target_version'] == '2.0.0'
    assert claimed['targets'][0]['code'] == 'MC-NEW'
    assert claimed['targets'][0]['image_count'] == 2

    # Claim tiep khi khong con pending -> 204
    assert client.post('/api/training-jobs/claim', headers=worker_hdrs).status_code == 204

    # GPU Worker tai dataset.zip
    ds = client.get(claimed['dataset_url'], headers=worker_hdrs)
    assert ds.status_code == 200
    with zipfile.ZipFile(io.BytesIO(ds.content), 'r') as zf:
        names = zf.namelist()
        assert 'dataset_manifest.json' in names
        manifest = json.loads(zf.read('dataset_manifest.json').decode('utf-8'))
        assert len(manifest['images']) == 2

    # GPU Worker gui goi .tar.gz hoan thanh -> tu tao ModelRelease draft
    bundle = _make_bundle('2.0.0')
    done = client.post(
        claimed['complete_url'],
        headers=worker_hdrs,
        data={'log': 'Train xong tren RTX 3060'},
        files={'file': ('pill-model-v2.0.0.tar.gz', bundle, 'application/gzip')},
    )
    assert done.status_code == 200
    done_job = done.json()
    assert done_job['status'] == 'done'
    assert done_job['release_id'] is not None

    releases = client.get('/api/model-releases', headers=admin_hdrs).json()
    assert len(releases) == 1
    assert releases[0]['version'] == '2.0.0'
    assert releases[0]['status'] == 'draft'
