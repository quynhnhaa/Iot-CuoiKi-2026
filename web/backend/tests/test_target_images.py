"""Anh mau va yeu cau train lai cua mau chuan."""
from uuid import uuid4
import pytest

from conftest import auth_headers

from app.models import Role

PNG = b'\x89PNG\r\n\x1a\nminimal-image-content'


@pytest.fixture
def admin(client):
    return auth_headers(client, 'quan-tri-anh-mau', Role.ADMIN)


def test_target_with_multiple_images_is_created(client, admin, tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'target_images_dir', tmp_path)
    response = client.post(
        '/api/targets/with-images',
        data={'code': 'THUOC-ANH', 'name': 'Thuoc co anh', 'recognition_label': 'drug_image'},
        files=[
            ('images', ('goc-1.png', PNG + b'1', 'image/png')),
            ('images', ('goc-2.png', PNG + b'2', 'image/png')),
        ],
        headers=admin,
    )
    assert response.status_code == 201
    target = response.json()
    assert target['image_count'] == 2
    assert len(list((tmp_path / str(target['id'])).iterdir())) == 2


def test_target_with_only_one_image_is_rejected(client, admin):
    response = client.post(
        '/api/targets/with-images',
        data={'code': 'THUOC-MOT-ANH', 'name': 'Khong du anh'},
        files=[('images', ('goc-1.png', PNG, 'image/png'))],
        headers=admin,
    )
    assert response.status_code == 422


def _make(client, admin, code, names=('a.png', 'b.png')):
    response = client.post(
        '/api/targets/with-images',
        data={'code': code, 'name': code},
        files=[('images', (n, PNG + code.encode() + n.encode(), 'image/png')) for n in names],
        headers=admin,
    )
    assert response.status_code == 201
    return response.json()['id']


def test_list_and_download_target_images(client, admin, tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'target_images_dir', tmp_path)
    target_id = _make(client, admin, 'XEM-ANH', ('mat-truoc.png', 'mat-sau.png'))
    listed = client.get(f'/api/targets/{target_id}/images', headers=admin)
    assert listed.status_code == 200
    items = listed.json()
    assert [i['original_name'] for i in items] == ['mat-truoc.png', 'mat-sau.png']
    assert set(items[0]) == {'id', 'original_name', 'created_at'}     # không lộ tên/đường dẫn lưu trữ

    image = client.get(f'/api/targets/{target_id}/images/{items[1]["id"]}', headers=admin)
    assert image.status_code == 200
    assert image.content == PNG + b'XEM-ANHmat-sau.png'
    assert image.headers['content-type'] == 'image/png'


def test_target_image_access_errors(client, admin, tmp_path, monkeypatch):
    from app.config import get_settings
    from app.models import TargetImage

    monkeypatch.setattr(get_settings(), 'target_images_dir', tmp_path)
    first = _make(client, admin, 'ANH-1')
    second = _make(client, admin, 'ANH-2')
    other_image = client.get(f'/api/targets/{second}/images', headers=admin).json()[0]['id']

    assert client.get(f'/api/targets/{first}/images/{other_image}', headers=admin).status_code == 404
    assert client.get('/api/targets/99999/images', headers=admin).status_code == 404
    assert client.get(f'/api/targets/{first}/images').status_code == 401

    # File mất trên đĩa, hoặc tên lưu trữ bị sửa trỏ ra ngoài thư mục -> 404
    own = client.get(f'/api/targets/{first}/images', headers=admin).json()
    session = client.session_factory()
    row = session.get(TargetImage, own[0]['id'])
    (tmp_path / str(first) / row.stored_name).unlink()
    session.get(TargetImage, own[1]['id']).stored_name = '../../etc/passwd'
    session.commit()
    session.close()
    for item in own:
        response = client.get(f'/api/targets/{first}/images/{item["id"]}', headers=admin)
        assert response.status_code == 404
        assert 'passwd' not in response.text and str(tmp_path) not in response.text


def test_viewer_can_see_target_images(client, admin, tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'target_images_dir', tmp_path)
    target_id = _make(client, admin, 'ANH-XEM')
    viewer = auth_headers(client, 'nguoi-xem-anh', Role.VIEWER)
    assert client.get(f'/api/targets/{target_id}/images', headers=viewer).status_code == 200


def test_target_image_errors_are_vietnamese(client, admin, tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'target_images_dir', tmp_path)
    target_id = _make(client, admin, 'ANH-VI')
    assert client.get('/api/targets/99999/images', headers=admin).json()['detail'] == 'Không tìm thấy mẫu chuẩn'
    assert client.get(f'/api/targets/{target_id}/images/99999', headers=admin).json()['detail'] == 'Không tìm thấy ảnh mẫu'


@pytest.mark.parametrize('code,name', [('', 'Tên'), ('   ', 'Tên'), ('MA', ''), ('MA', '  ')])
def test_target_requires_code_and_name(client, admin, tmp_path, monkeypatch, code, name):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'target_images_dir', tmp_path)
    plain = client.post('/api/targets', json={'code': code, 'name': name}, headers=admin)
    assert plain.status_code == 422
    with_images = client.post(
        '/api/targets/with-images',
        data={'code': code, 'name': name},
        files=[('images', (n, PNG + uuid4().bytes, 'image/png')) for n in ('a.png', 'b.png')],
        headers=admin,
    )
    assert with_images.status_code == 422
    assert isinstance(with_images.json()['detail'], str) or with_images.json()['detail']
    assert client.get('/api/targets', headers=admin).json() == []


def test_target_fields_are_trimmed(client, admin, tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'target_images_dir', tmp_path)
    plain = client.post(
        '/api/targets', json={'code': ' MA-1 ', 'name': ' Tên ', 'recognition_label': '  ', 'note': ' '},
        headers=admin,
    ).json()
    assert (plain['code'], plain['name'], plain['recognition_label'], plain['note']) == ('MA-1', 'Tên', None, None)
    with_images = client.post(
        '/api/targets/with-images',
        data={'code': ' MA-2 ', 'name': ' Tên 2 ', 'recognition_label': ' lab2 '},
        files=[('images', (n, PNG + uuid4().bytes, 'image/png')) for n in ('a.png', 'b.png')],
        headers=admin,
    ).json()
    assert (with_images['code'], with_images['name'], with_images['recognition_label']) == ('MA-2', 'Tên 2', 'lab2')


def _jpeg(width=1200, height=900):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new('RGB', (width, height), (120, 80, 40)).save(buf, 'JPEG', quality=95)
    return buf.getvalue()


def test_list_targets_includes_cover_image(client, admin, tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'target_images_dir', tmp_path)
    target_id = _make(client, admin, 'BIA')
    client.post('/api/targets', json={'code': 'KHONG-ANH', 'name': 'x'}, headers=admin)
    rows = {t['code']: t for t in client.get('/api/targets', headers=admin).json()}
    first = client.get(f'/api/targets/{target_id}/images', headers=admin).json()[0]['id']
    assert rows['BIA']['cover_image_id'] == first
    assert rows['KHONG-ANH']['cover_image_id'] is None


def test_thumbnail_is_small_jpeg_and_cached(client, admin, tmp_path, monkeypatch):
    import io

    from PIL import Image

    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'target_images_dir', tmp_path)
    big = _jpeg()
    created = client.post(
        '/api/targets/with-images',
        data={'code': 'THU-NHO', 'name': 'Thu nho'},
        files=[('images', (n, big + n.encode(), 'image/jpeg')) for n in ('a.jpg', 'b.jpg')],
        headers=admin,
    ).json()
    image_id = client.get(f'/api/targets/{created["id"]}/images', headers=admin).json()[0]['id']
    url = f'/api/targets/{created["id"]}/images/{image_id}/thumb'

    first = client.get(url, headers=admin)
    assert first.status_code == 200 and first.headers['content-type'] == 'image/jpeg'
    with Image.open(io.BytesIO(first.content)) as thumb:
        assert max(thumb.size) == 320 and thumb.size == (320, 240)   # giữ tỉ lệ
    assert len(first.content) < len(big) / 5
    cached = list((tmp_path / str(created['id']) / '.thumbs').iterdir())
    assert len(cached) == 1
    assert client.get(url, headers=admin).content == first.content

    # Không chen ảnh thu nhỏ vào dataset train
    assert len(client.get(f'/api/targets/{created["id"]}/images', headers=admin).json()) == 2


def test_thumbnail_of_undecodable_image_falls_back_to_original(client, admin, tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'target_images_dir', tmp_path)
    target_id = _make(client, admin, 'ANH-HONG')          # PNG giả, Pillow không đọc được
    image = client.get(f'/api/targets/{target_id}/images', headers=admin).json()[0]
    response = client.get(f'/api/targets/{target_id}/images/{image["id"]}/thumb', headers=admin)
    assert response.status_code == 200 and response.content.startswith(PNG)
    assert client.get(f'/api/targets/{target_id}/images/99999/thumb', headers=admin).status_code == 404
