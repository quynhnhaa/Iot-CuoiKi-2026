"""Them cot objects_json (tung vien may nhan ra) cho bang tray_results.

    cd web/backend
    .venv/bin/python migrations/008_add_tray_result_objects.py

Cot cho phep NULL: ket qua cu va may cu khong gui tung vien van doc binh thuong.
"""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import text  # noqa: E402

from app.db import engine  # noqa: E402


def main() -> int:
    with engine.begin() as connection:
        if engine.dialect.name == 'sqlite':
            columns = {row[1] for row in connection.execute(text('PRAGMA table_info(tray_results)'))}
        else:
            columns = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name = 'tray_results'"
                    )
                )
            }
        if not columns:
            print('Chua co bang tray_results; backend se tu tao khi khoi dong.')
            return 0
        if 'objects_json' in columns:
            print('objects_json da ton tai; khong lam gi them.')
            return 0
        connection.execute(text('ALTER TABLE tray_results ADD COLUMN objects_json TEXT'))

    print('Xong: tray_results da co objects_json.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
