"""Ket luan dung thuoc / sai thuoc / vien be cho ket qua khay — MOT cho duy nhat tinh.

Backend tinh luc nhan ket qua khay va luu vao `tray_results` (cot correct/wrong/broken,
`verdict` cua tung vien trong objects_json). Trang me, thong ke, CSV chi doc lai, khong tu tinh.

Luu luon duoc vi ket luan khong doi sau khi tinh: me khong doi duoc mau thuoc (API chi doi
trang thai) va mau thuoc khong sua duoc (targets chi co tao moi).

Quy tac (giu dung nhu giao dien truoc day):
- Nhan "vien be" (Pi gop vien loi vao nhan ``broken``) -> broken.
- Nhan trung ``recognition_label`` / ma / ten cua mau (bo dau, khong phan biet hoa thuong) -> correct.
- Con lai (ke ca khong ro nhan) -> wrong.
"""
import unicodedata

from app.models import Target

BROKEN_LABELS = {'broken', 'defective', 'cracked', 'vien be', 'sut vo', 'be vo'}
VERDICTS = ('correct', 'wrong', 'broken')


def normalized(value: str) -> str:
    """Bo dau tieng Viet (NFD, bo dau ket hop), bo khoang trang dau cuoi, chu thuong."""
    decomposed = unicodedata.normalize('NFD', value.strip())
    return ''.join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def accepted_labels(target: Target | None) -> set[str]:
    if target is None:
        return set()
    return {normalized(label) for label in (target.recognition_label, target.code, target.name) if label}


def label_verdict(label: str | None, accepted: set[str]) -> str:
    if label and normalized(label) in BROKEN_LABELS:
        return 'broken'
    return 'correct' if label and normalized(label) in accepted else 'wrong'


def pill_verdict(pill: dict, accepted: set[str]) -> str:
    """Mot vien: model bao loi (DEFECTIVE) thi la vien be, nhu cach Pi gop vao nhan broken."""
    if pill.get('defect') == 'DEFECTIVE':
        return 'broken'
    return label_verdict(pill.get('label'), accepted)


def summarize_counts(counts: list[dict], target: Target | None) -> dict[str, int]:
    accepted = accepted_labels(target)
    summary = {verdict: 0 for verdict in VERDICTS}
    for item in counts:
        summary[label_verdict(item.get('label'), accepted)] += int(item.get('count') or 0)
    return summary


def with_pill_verdicts(objects: list[dict] | None, target: Target | None) -> list[dict] | None:
    if objects is None:
        return None
    accepted = accepted_labels(target)
    return [{**pill, 'verdict': pill_verdict(pill, accepted)} for pill in objects]
