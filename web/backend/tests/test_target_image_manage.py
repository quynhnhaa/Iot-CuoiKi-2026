"""Bổ sung và xoá ảnh mẫu của mẫu chuẩn đã có."""
import pytest
from conftest import auth_headers

from app.models import Role

PNG = b'\x89PNG\r\n\x1a\n'


def png(tag: str) -> bytes:
    return PNG + tag.encode()


@pytest.fixture
def ctx(client, tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'target_images_dir', tmp_path)
    return {'admin': auth_headers(client, 'quan-ly-anh', Role.ADMIN), 'dir': tmp_path}


def make(client, admin, code, tags=('a', 'b')):
    response = client.post(
        '/api/targets/with-images', headers=admin, data={'code': code, 'name': code},
        files=[('images', (f'{code}-{t}.png', png(f'{code}-{t}'), 'image/png')) for t in tags],
    )
    assert response.status_code == 201, response.text
    return response.json()['id']


def images(client, admin, target_id):
    return client.get(f'/api/targets/{target_id}/images', headers=admin).json()


def add(client, admin, target_id, files):
    return client.post(
        f'/api/targets/{target_id}/images', headers=admin,
        files=[('images', (name, data, 'image/png')) for name, data in files],
    )


def test_add_images_appends_and_returns_target(client, ctx):
    tid = make(client, ctx['admin'], 'T1')
    response = add(client, ctx['admin'], tid, [('moi-1.png', png('m1')), ('moi-2.png', png('m2'))])
    assert response.status_code == 201, response.text
    assert response.json()['image_count'] == 4
    assert [i['original_name'] for i in images(client, ctx['admin'], tid)][-2:] == ['moi-1.png', 'moi-2.png']
    assert len(list((ctx['dir'] / str(tid)).glob('*.png'))) == 4


def test_add_rejects_duplicates_in_same_target_other_target_and_same_request(client, ctx):
    t1 = make(client, ctx['admin'], 'T1')
    t2 = make(client, ctx['admin'], 'T2')
    same_target = add(client, ctx['admin'], t1, [('lai.png', png('T1-a'))])
    assert same_target.status_code == 409 and 'T1' in same_target.json()['detail']
    other_target = add(client, ctx['admin'], t2, [('nham.png', png('T1-b'))])
    assert other_target.status_code == 409
    assert 'T1' in other_target.json()['detail'] and 'nham.png' in other_target.json()['detail']
    twice = add(client, ctx['admin'], t2, [('x.png', png('z')), ('y.png', png('z'))])
    assert twice.status_code == 409
    # Bị từ chối thì không ghi gì: số ảnh và file trên đĩa giữ nguyên
    assert len(images(client, ctx['admin'], t2)) == 2
    assert len(list((ctx['dir'] / str(t2)).glob('*.png'))) == 2


def test_create_with_images_rejects_image_of_another_target(client, ctx):
    make(client, ctx['admin'], 'T1')
    response = client.post(
        '/api/targets/with-images', headers=ctx['admin'], data={'code': 'T3', 'name': 'T3'},
        files=[('images', ('ok.png', png('ok'), 'image/png')), ('images', ('nham.png', png('T1-a'), 'image/png'))],
    )
    assert response.status_code == 409 and 'T1' in response.json()['detail']
    assert [t['code'] for t in client.get('/api/targets', headers=ctx['admin']).json()] == ['T1']


def test_add_validation_errors(client, ctx):
    tid = make(client, ctx['admin'], 'T1')
    assert add(client, ctx['admin'], 99999, [('a.png', png('q'))]).status_code == 404
    assert add(client, ctx['admin'], tid, [('a.txt', b'hello')]).status_code == 422
    too_many = [(f'{i}.png', png(f'n{i}')) for i in range(51)]
    assert add(client, ctx['admin'], tid, too_many).status_code == 422
    viewer = auth_headers(client, 'chi-xem', Role.VIEWER)
    assert client.post(
        f'/api/targets/{tid}/images', headers=viewer, files=[('images', ('a.png', png('v'), 'image/png'))]
    ).status_code == 403


def test_delete_image_removes_row_file_and_thumbnail_but_keeps_two(client, ctx):
    tid = make(client, ctx['admin'], 'T1', tags=('a', 'b', 'c'))
    first, second, third = images(client, ctx['admin'], tid)
    folder = ctx['dir'] / str(tid)
    thumbs = folder / '.thumbs'
    thumbs.mkdir()
    from app.models import TargetImage

    session = client.session_factory()
    stored = session.get(TargetImage, first['id']).stored_name
    session.close()
    (thumbs / f'{stored.rsplit(".", 1)[0]}-320.jpg').write_bytes(b'thumb')

    deleted = client.delete(f'/api/targets/{tid}/images/{first["id"]}', headers=ctx['admin'])
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()['image_count'] == 2 and deleted.json()['cover_image_id'] == second['id']
    assert not (folder / stored).exists() and not list(thumbs.iterdir())

    blocked = client.delete(f'/api/targets/{tid}/images/{second["id"]}', headers=ctx['admin'])
    assert blocked.status_code == 409 and 'ít nhất 2' in blocked.json()['detail']
    assert len(images(client, ctx['admin'], tid)) == 2


def test_delete_errors(client, ctx):
    t1 = make(client, ctx['admin'], 'T1', tags=('a', 'b', 'c'))
    t2 = make(client, ctx['admin'], 'T2')
    other = images(client, ctx['admin'], t2)[0]['id']
    assert client.delete(f'/api/targets/{t1}/images/{other}', headers=ctx['admin']).status_code == 404
    assert client.delete(f'/api/targets/{t1}/images/99999', headers=ctx['admin']).status_code == 404
    operator = auth_headers(client, 'van-hanh', Role.OPERATOR)
    mine = images(client, ctx['admin'], t1)[0]['id']
    assert client.delete(f'/api/targets/{t1}/images/{mine}', headers=operator).status_code == 403


def test_deleted_file_missing_on_disk_still_deletes_row(client, ctx):
    from app.models import TargetImage

    tid = make(client, ctx['admin'], 'T1', tags=('a', 'b', 'c'))
    image_id = images(client, ctx['admin'], tid)[0]['id']
    session = client.session_factory()
    (ctx['dir'] / str(tid) / session.get(TargetImage, image_id).stored_name).unlink()
    session.close()
    assert client.delete(f'/api/targets/{tid}/images/{image_id}', headers=ctx['admin']).status_code == 200
    assert len(images(client, ctx['admin'], tid)) == 2
