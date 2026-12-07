"""Tao 2 bang cho thong bao trong ung dung.

    cd web/backend
    .venv/Scripts/python migrations/007_create_notifications.py

Backend tu tao bang con thieu luc khoi dong, nen script nay chi can khi muon
tao bang truoc ma khong chay backend.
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
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY,
                kind VARCHAR(48) NOT NULL,
                level VARCHAR(16) NOT NULL DEFAULT 'info',
                title VARCHAR(200) NOT NULL,
                message TEXT NOT NULL,
                link VARCHAR(255),
                recipient_user_id INTEGER REFERENCES users(id),
                audience_role VARCHAR(16),
                actor_user_id INTEGER REFERENCES users(id),
                created_at DATETIME NOT NULL
            )
        '''))
        connection.execute(text('''
            CREATE INDEX IF NOT EXISTS ix_notifications_recipient
            ON notifications (recipient_user_id, id)
        '''))
        connection.execute(text('''
            CREATE TABLE IF NOT EXISTS notification_reads (
                notification_id INTEGER NOT NULL REFERENCES notifications(id) ON DELETE CASCADE,
                user_id INTEGER NOT NULL REFERENCES users(id),
                read_at DATETIME NOT NULL,
                PRIMARY KEY (notification_id, user_id)
            )
        '''))


def main() -> int:
    run_migration(engine)
    print('Xong: da co cac bang notifications, notification_reads.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
