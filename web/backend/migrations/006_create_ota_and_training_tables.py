"""Tao 3 bang cho luong OTA model AI va hang doi train tren may GPU.

    cd web/backend
    .venv/Scripts/python migrations/006_create_ota_and_training_tables.py
"""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import text  # noqa: E402

from app.db import engine  # noqa: E402


def run_migration(target_engine=engine) -> None:
    with target_engine.begin() as connection:
        connection.execute(text('''
            CREATE TABLE IF NOT EXISTS model_releases (
                id INTEGER PRIMARY KEY,
                version VARCHAR(64) NOT NULL UNIQUE,
                status VARCHAR(16) NOT NULL DEFAULT 'draft',
                filename VARCHAR(255) NOT NULL,
                stored_name VARCHAR(128) NOT NULL UNIQUE,
                sha256 VARCHAR(64) NOT NULL,
                size_bytes INTEGER NOT NULL,
                manifest_json TEXT NOT NULL,
                changelog TEXT,
                uploaded_by INTEGER REFERENCES users(id),
                published_by INTEGER REFERENCES users(id),
                created_at DATETIME NOT NULL,
                published_at DATETIME
            )
        '''))
        connection.execute(text('''
            CREATE TABLE IF NOT EXISTS device_ota_status (
                id INTEGER PRIMARY KEY,
                machine_user_id INTEGER NOT NULL UNIQUE REFERENCES users(id),
                current_version VARCHAR(64),
                target_version VARCHAR(64),
                state VARCHAR(32) NOT NULL DEFAULT 'idle',
                last_error TEXT,
                updated_at DATETIME NOT NULL
            )
        '''))
        connection.execute(text('''
            CREATE TABLE IF NOT EXISTS training_jobs (
                id INTEGER PRIMARY KEY,
                target_version VARCHAR(64) NOT NULL,
                status VARCHAR(16) NOT NULL DEFAULT 'pending',
                note TEXT,
                requested_by INTEGER REFERENCES users(id),
                worker_user_id INTEGER REFERENCES users(id),
                release_id INTEGER REFERENCES model_releases(id),
                log TEXT,
                created_at DATETIME NOT NULL,
                started_at DATETIME,
                last_seen_at DATETIME,
                finished_at DATETIME
            )
        '''))
        if target_engine.dialect.name == 'sqlite':
            job_columns = {row[1] for row in connection.execute(text('PRAGMA table_info(training_jobs)'))}
            ts_type = 'DATETIME'
        else:
            job_columns = {
                row[0]
                for row in connection.execute(
                    text("SELECT column_name FROM information_schema.columns WHERE table_name = 'training_jobs'")
                )
            }
            ts_type = 'TIMESTAMP'
        if 'last_seen_at' not in job_columns:
            connection.execute(text(f'ALTER TABLE training_jobs ADD COLUMN last_seen_at {ts_type}'))

        connection.execute(text('''
            CREATE UNIQUE INDEX IF NOT EXISTS uq_model_releases_single_published
            ON model_releases (status)
            WHERE status = 'published'
        '''))
        connection.execute(text('''
            CREATE UNIQUE INDEX IF NOT EXISTS uq_training_jobs_active_version
            ON training_jobs (target_version)
            WHERE status IN ('pending', 'running')
        '''))


def main() -> int:
    run_migration(engine)
    print('Xong: da co cac bang model_releases, device_ota_status, training_jobs.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
