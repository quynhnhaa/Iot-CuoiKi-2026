"""Bu cot moi cho DB da co san (create_all khong them cot vao bang cu).

Chi them cot cho phep NULL, chay lai nhieu lan khong sao. Goi luc backend khoi dong
va tu cac script trong migrations/.
"""
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

# (bang, cot, kieu SQL) — cot moi them sau khi da co bang.
ADDED_COLUMNS = [
    ('tray_results', 'objects_json', 'TEXT'),
]


def ensure_added_columns(engine: Engine) -> list[str]:
    """Them cac cot con thieu; tra ve danh sach 'bang.cot' vua them."""
    added = []
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    with engine.begin() as connection:
        for table, column, sql_type in ADDED_COLUMNS:
            if table not in tables:
                continue
            if column in {item['name'] for item in inspector.get_columns(table)}:
                continue
            connection.execute(text(f'ALTER TABLE {table} ADD COLUMN {column} {sql_type}'))
            added.append(f'{table}.{column}')
    return added
