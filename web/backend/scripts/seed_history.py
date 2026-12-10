"""Them me dem minh hoa cho cac ngay truoc, de trang Thong ke co hinh dang.

    cd web/backend
    .venv/bin/python scripts/seed_history.py             # them (sao luu quanly.db truoc)
    .venv/bin/python scripts/seed_history.py --remove    # xoa toan bo du lieu minh hoa

Day **khong phai** ket qua may chay that. Moi me minh hoa co ghi chu bat dau bang
DEMO_NOTE de nhan ra va xoa duoc; me that khong bi dong toi.

Cac bang van khop nhau vi script khong tu dat so: moi khay sinh danh sach vien
(objects_json) roi dung chinh `tray_verdict` cua backend de tinh counts_json va cot
correct / wrong / broken — dung nhu luc nhan ket qua that tu may. Trang me, trang
Thong ke va CSV deu cong lai tu cac cot nay.
"""
import argparse
import json
import random
import shutil
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import delete, select  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db import SessionLocal  # noqa: E402
from app.models import Batch, BatchStatus, Target, TrayResult  # noqa: E402
from app.services.training_targets import target_label  # noqa: E402
from app.services.tray_verdict import VERDICTS, with_pill_verdicts  # noqa: E402

DEMO_NOTE = '[Demo] Dữ liệu minh hoạ cho trang Thống kê'
VN = timezone(timedelta(hours=7))
OPERATORS = ['Thu Hà', 'Minh Quân', None]


def first_real_day(session) -> date:
    """Ngay (gio VN) cua me that som nhat; du lieu minh hoa chi nam truoc ngay nay."""
    first = session.scalar(
        select(Batch.created_at).where((Batch.note.is_(None)) | (Batch.note != DEMO_NOTE)).order_by(Batch.created_at)
    )
    if first is None:
        return datetime.now(VN).date()
    return first.replace(tzinfo=timezone.utc).astimezone(VN).date()


def make_pills(rng: random.Random, target: Target, others: list[Target]) -> list[dict]:
    """Mot khay 3-8 vien: phan lon dung thuoc, thinh thoang lan thuoc khac hoac vien be."""
    own = target_label(target)
    pills = []
    count = rng.randint(3, 8)
    for index in range(count):
        roll = rng.random()
        if roll < 0.10 and others:
            label, defect = target_label(rng.choice(others)), 'NORMAL'
        elif roll < 0.18:
            label, defect = own, 'DEFECTIVE'
        else:
            label, defect = own, 'NORMAL'
        col, row = index % 4, index // 4
        pills.append(
            {
                'id': index + 1,
                'label': label,
                'confidence': round(rng.uniform(0.90, 0.995), 4),
                'defect': defect,
                'p_defect': round(rng.uniform(0.6, 0.98) if defect == 'DEFECTIVE' else rng.uniform(0.005, 0.3), 4),
                'bbox': [
                    round(0.08 + col * 0.22 + rng.uniform(0, 0.04), 5),
                    round(0.15 + row * 0.38 + rng.uniform(0, 0.05), 5),
                    round(rng.uniform(0.09, 0.12), 5),
                    round(rng.uniform(0.15, 0.19), 5),
                ],
            }
        )
    return pills


def counts_of(pills: list[dict]) -> list[dict]:
    """Nhu Pi: vien loi gop vao nhan 'broken', con lai dem theo nhan."""
    tally: dict[str, int] = {}
    for pill in pills:
        key = 'broken' if pill['defect'] == 'DEFECTIVE' else pill['label']
        tally[key] = tally.get(key, 0) + 1
    return [{'label': label, 'count': n} for label, n in sorted(tally.items(), key=lambda kv: -kv[1])]


def seed(session, rng: random.Random, days: int) -> tuple[int, int]:
    targets = list(session.scalars(select(Target).order_by(Target.id)))
    if not targets:
        raise SystemExit('Chua co mau chuan nao.')
    end = first_real_day(session)
    batches = trays = 0
    for offset in range(days, 0, -1):
        day = end - timedelta(days=offset)
        if day.weekday() == 6 or rng.random() < 0.12:
            continue  # Chu nhat va vai ngay may nghi
        clock = datetime.combine(day, datetime.min.time(), VN) + timedelta(hours=7, minutes=rng.randint(0, 50))
        for _ in range(rng.randint(1, 4)):
            target = rng.choice(targets)
            others = [t for t in targets if t.id != target.id]
            created = clock
            started = created + timedelta(seconds=rng.randint(5, 30))
            status = BatchStatus.ABORTED if rng.random() < 0.08 else BatchStatus.DONE
            batch = Batch(
                target_id=target.id,
                status=status,
                operator=rng.choice(OPERATORS),
                note=DEMO_NOTE,
                created_at=created.astimezone(timezone.utc).replace(tzinfo=None),
                started_at=started.astimezone(timezone.utc).replace(tzinfo=None),
            )
            session.add(batch)
            session.flush()
            at = started
            for tray_number in range(1, rng.randint(1, 3) + 1):
                at += timedelta(seconds=rng.randint(20, 40))
                pills = with_pill_verdicts(make_pills(rng, target, others), target)
                tally = {v: sum(p['verdict'] == v for p in pills) for v in VERDICTS}
                naive = at.astimezone(timezone.utc).replace(tzinfo=None)
                session.add(
                    TrayResult(
                        batch_id=batch.id,
                        tray_number=tray_number,
                        counts_json=json.dumps(counts_of(pills), ensure_ascii=False),
                        objects_json=json.dumps(pills, ensure_ascii=False),
                        image_path=None,
                        created_at=naive,
                        updated_at=naive,
                        **tally,
                    )
                )
                trays += 1
            batch.finished_at = (at + timedelta(seconds=rng.randint(5, 20))).astimezone(timezone.utc).replace(tzinfo=None)
            batches += 1
            clock = at + timedelta(minutes=rng.randint(25, 150))
    session.commit()
    return batches, trays


def remove(session) -> int:
    ids = list(session.scalars(select(Batch.id).where(Batch.note == DEMO_NOTE)))
    if ids:
        session.execute(delete(TrayResult).where(TrayResult.batch_id.in_(ids)))
        session.execute(delete(Batch).where(Batch.id.in_(ids)))
        session.commit()
    return len(ids)


def backup_db() -> None:
    url = get_settings().database_url
    if not url.startswith('sqlite:///'):
        return
    path = Path(url.removeprefix('sqlite:///'))
    if not path.is_absolute():
        path = (BACKEND_DIR / path).resolve()
    copy = path.with_name(f'{path.stem}.backup-{datetime.now():%Y%m%d-%H%M%S}{path.suffix}')
    shutil.copy2(path, copy)
    print(f'Da sao luu CSDL: {copy}')


def main() -> int:
    parser = argparse.ArgumentParser(description='Them/xoa me dem minh hoa cho trang Thong ke')
    parser.add_argument('--remove', action='store_true', help='Xoa toan bo me minh hoa')
    parser.add_argument('--days', type=int, default=30, help='So ngay truoc me that dau tien')
    parser.add_argument('--seed', type=int, default=20261210)
    args = parser.parse_args()
    backup_db()
    session = SessionLocal()
    try:
        if args.remove:
            print(f'Da xoa {remove(session)} me minh hoa.')
            return 0
        if session.scalar(select(Batch.id).where(Batch.note == DEMO_NOTE).limit(1)):
            print('Da co du lieu minh hoa; chay --remove truoc neu muon tao lai.')
            return 1
        batches, trays = seed(session, random.Random(args.seed), args.days)
        print(f'Da them {batches} me minh hoa ({trays} khay).')
    finally:
        session.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
