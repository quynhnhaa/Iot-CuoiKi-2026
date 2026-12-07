"""Them cot recognizer cho bang training_jobs (chon model nhan dien khi bam Huan luyen).

    cd web/backend
    .venv/Scripts/python migrations/007_add_training_job_recognizer.py

Job cu (tao truoc migration nay) nhan gia tri mac dinh 'dinov2_small', trung model nhan dien
mac dinh cua goi Pi 4.
"""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import text  # noqa: E402

from app.db import engine  # noqa: E402


def run_migration(target_engine=engine) -> None:
    with target_engine.begin() as connection:
        if target_engine.dialect.name == 'sqlite':
            tables = {row[0] for row in connection.execute(text("SELECT name FROM sqlite_master WHERE type='table'"))}
            if 'training_jobs' not in tables:
                raise RuntimeError('Chua co bang training_jobs: chay migration 006 truoc.')
            columns = {row[1] for row in connection.execute(text('PRAGMA table_info(training_jobs)'))}
        else:
            columns = {
                row[0] for row in connection.execute(text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'training_jobs' AND table_schema = current_schema()"
                ))
            }
            if not columns:
                raise RuntimeError('Chua co bang training_jobs: chay migration 006 truoc.')
        if 'recognizer' not in columns:
            connection.execute(text(
                "ALTER TABLE training_jobs ADD COLUMN recognizer VARCHAR(32) NOT NULL DEFAULT 'dinov2_small'"
            ))


def main() -> int:
    run_migration()
    print('Xong: da them cot recognizer cho training_jobs.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
