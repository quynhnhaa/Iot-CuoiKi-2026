"""Bu cot moi cho DB da co san (create_all khong them cot vao bang cu).

Chi them cot cho phep NULL, chay lai nhieu lan khong sao. Goi luc backend khoi dong
va tu cac script trong migrations/.
"""
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

# (bang, cot, kieu SQL) — cot moi them sau khi da co bang.
ADDED_COLUMNS = [
    ('tray_results', 'objects_json', 'TEXT'),
    ('tray_results', 'correct', 'INTEGER NOT NULL DEFAULT 0'),
    ('tray_results', 'wrong', 'INTEGER NOT NULL DEFAULT 0'),
    ('tray_results', 'broken', 'INTEGER NOT NULL DEFAULT 0'),
    ('training_jobs', 'target_ids_json', 'TEXT'),
    ('batches', 'model_version', 'VARCHAR(32)'),
]
VERDICT_COLUMNS = {'tray_results.correct', 'tray_results.wrong', 'tray_results.broken'}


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
    if VERDICT_COLUMNS & set(added):
        backfill_tray_verdicts(engine)
    return added


def backfill_tray_verdicts(engine: Engine) -> int:
    """Tinh lai ket luan dung/sai/be cho moi khay da luu (DB cu chua co cot ket luan)."""
    import json

    from sqlalchemy.orm import Session

    from app.models import Batch, Target, TrayResult
    from app.services.tray_verdict import summarize_counts, with_pill_verdicts

    with Session(engine) as session:
        results = list(session.query(TrayResult))
        for result in results:
            batch = session.get(Batch, result.batch_id)
            target = session.get(Target, batch.target_id) if batch else None
            summary = summarize_counts(json.loads(result.counts_json or '[]'), target)
            result.correct, result.wrong, result.broken = summary['correct'], summary['wrong'], summary['broken']
            if result.objects_json:
                result.objects_json = json.dumps(
                    with_pill_verdicts(json.loads(result.objects_json), target), ensure_ascii=False
                )
        session.commit()
        return len(results)
