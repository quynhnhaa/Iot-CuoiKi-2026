import hashlib
import io
import json
import tarfile

from conftest import auth_headers, make_user


def _make_bundle_bytes(version: str, *, corrupt_hash: bool = False) -> bytes:
    payload = f'demo-model-weights-{version}'.encode('utf-8')
    digest = hashlib.sha256(payload).hexdigest()
    if corrupt_hash:
        digest = '0' * 64
    manifest = {
        'schema_version': 1,
        'version': version,
        'supported_targets': ['MC-064'],
        'notes': f'Ghi chu {version}',
        'files': {'detector.stub': digest},
    }
    manifest_bytes = json.dumps(manifest).encode('utf-8')

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as archive:
        m_info = tarfile.TarInfo('manifest.json')
        m_info.size = len(manifest_bytes)
        archive.addfile(m_info, io.BytesIO(manifest_bytes))

        w_info = tarfile.TarInfo('detector.stub')
        w_info.size = len(payload)
        archive.addfile(w_info, io.BytesIO(payload))
    return buf.getvalue()


def test_ota_upload_publish_download_and_report(client, tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'model_releases_dir', tmp_path / 'releases')

    admin_hdrs = auth_headers(client, 'ota-admin', 'admin')
    op_hdrs = auth_headers(client, 'ota-op', 'operator')
    _, api_key = make_user(client, 'pi-quay-1', 'machine')
    pi_hdrs = {'X-API-Key': api_key}

    # Chua co ban nao xuat ban -> 404
    assert client.get('/api/device/model/latest', headers=pi_hdrs).status_code == 404

    # Operator khong duoc upload/xuat ban; admin khong goi duoc endpoint device
    bundle_v1 = _make_bundle_bytes('1.0.0')
    assert (
        client.post(
            '/api/model-releases',
            headers=op_hdrs,
            files={'file': ('model-v1.0.0.tar.gz', bundle_v1, 'application/gzip')},
        ).status_code
        == 403
    )
    assert client.get('/api/device/model/latest', headers=admin_hdrs).status_code == 403

    # Goi sai SHA-256 bi tu choi 422
    bad_bundle = _make_bundle_bytes('1.0.0', corrupt_hash=True)
    assert (
        client.post(
            '/api/model-releases',
            headers=admin_hdrs,
            files={'file': ('bad.tar.gz', bad_bundle, 'application/gzip')},
        ).status_code
        == 422
    )

    # Admin upload v1.0.0 (draft) -> Pi chua thay
    up1 = client.post(
        '/api/model-releases',
        headers=admin_hdrs,
        data={'changelog': 'Ban khoi dau'},
        files={'file': ('pill-model-v1.0.0.tar.gz', bundle_v1, 'application/gzip')},
    )
    assert up1.status_code == 201
    rel1 = up1.json()
    assert rel1['version'] == '1.0.0'
    assert rel1['status'] == 'draft'
    assert rel1['uploaded_by_username'] == 'ota-admin'
    assert rel1['published_by_username'] is None
    assert client.get('/api/device/model/latest', headers=pi_hdrs).status_code == 404
    assert client.get('/api/device/model/1.0.0/download', headers=pi_hdrs).status_code == 404

    # Admin publish v1.0.0 -> Pi thay va tai duoc dung SHA-256
    pub1 = client.post(f'/api/model-releases/{rel1["id"]}/publish', headers=admin_hdrs)
    assert pub1.status_code == 200
    assert pub1.json()['status'] == 'published'
    assert pub1.json()['published_by_username'] == 'ota-admin'

    latest = client.get('/api/device/model/latest', headers=pi_hdrs)
    assert latest.status_code == 200
    assert latest.json()['version'] == '1.0.0'
    assert latest.json()['sha256'] == hashlib.sha256(bundle_v1).hexdigest()

    dl = client.get(latest.json()['download_url'], headers=pi_hdrs)
    assert dl.status_code == 200
    assert dl.content == bundle_v1
    assert dl.headers['X-Model-SHA256'] == latest.json()['sha256']

    # Pi bao cao trang thai applied -> admin xem duoc o /devices
    rep = client.post(
        '/api/device/model/report',
        headers=pi_hdrs,
        json={'current_version': '1.0.0', 'target_version': '1.0.0', 'state': 'applied'},
    )
    assert rep.status_code == 200
    devices = client.get('/api/model-releases/devices', headers=admin_hdrs).json()
    assert len(devices) == 1
    assert devices[0]['machine_username'] == 'pi-quay-1'
    assert devices[0]['current_version'] == '1.0.0'
    assert devices[0]['state'] == 'applied'

    # Upload & publish v1.1.0 -> v1.0.0 tu dong chuyen sang archived
    bundle_v2 = _make_bundle_bytes('1.1.0')
    rel2 = client.post(
        '/api/model-releases',
        headers=admin_hdrs,
        files={'file': ('pill-model-v1.1.0.tar.gz', bundle_v2, 'application/gzip')},
    ).json()
    client.post(f'/api/model-releases/{rel2["id"]}/publish', headers=admin_hdrs)
    releases = {r['version']: r['status'] for r in client.get('/api/model-releases', headers=admin_hdrs).json()}
    assert releases == {'1.1.0': 'published', '1.0.0': 'archived'}

    # Phan trang limit / offset
    page1 = client.get('/api/model-releases?limit=1&offset=0', headers=admin_hdrs).json()
    page2 = client.get('/api/model-releases?limit=1&offset=1', headers=admin_hdrs).json()
    assert [r['version'] for r in page1] == ['1.1.0']
    assert [r['version'] for r in page2] == ['1.0.0']
