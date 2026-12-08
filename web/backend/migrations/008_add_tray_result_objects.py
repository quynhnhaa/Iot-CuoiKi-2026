"""Them cot objects_json (tung vien may nhan ra) cho bang tray_results.

    cd web/backend
    .venv/bin/python migrations/008_add_tray_result_objects.py

Cot cho phep NULL: ket qua cu va may cu khong gui tung vien van doc binh thuong.
Backend cung tu them cot nay luc khoi dong (app/schema_upgrade.py); script nay de chay tay.
"""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.db import engine  # noqa: E402
from app.schema_upgrade import ensure_added_columns  # noqa: E402


def main() -> int:
    added = ensure_added_columns(engine)
    print(f'Xong: da them {", ".join(added)}.' if added else 'Khong thieu cot nao; khong lam gi them.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
