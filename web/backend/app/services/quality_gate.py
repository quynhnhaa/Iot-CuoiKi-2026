"""Cong chat luong xuat ban mo hinh Recognition (Publish Quality Gate).

Pham vi do an:
- Chi tu dong danh gia mo hinh Recognition (FGVC-PIM) khi cap nhat mau thuoc tu Web.
- Detector va Defect la hai mo hinh co dinh: kiem tra SHA-256 va tuong thich,
  khong bat buoc evaluate chuyen sau lai moi lan train Recognition.
- Kiem tra Verifier (neu co trong goi): bat buoc khop trong so Recognition moi,
  du so lop va co danh gia xac minh sau cap nhat.
- Phan biet ro Publish phuc vu thu nghiem do an voi viec cap phat thuoc thuc te
  (van bi khoa fail-closed boi decision_simulator.py).
- Gioi han tin cay hien tai: cac chi so trong manifest.evaluation do GPU worker
  (vai tro trainer) tu khai bao sau khi danh gia tren tap test co dinh. Cong hien
  tai chan duoc sai sot trung thuc va thieu tuong thich; viec doi chieu/danh gia
  doc lap phia server (chong so lieu bi gia mao hoac dung nham file cu) la buoc
  nang cap o giai doan sau.
"""
from __future__ import annotations

import math
from typing import Any, Literal

from app.config import Settings
from app.models.model_release import ReleaseStatus
from app.schemas.model_release import QualityGateDelta, QualityGateMetrics, QualityGateResult

ACADEMIC_SCOPE_WARNING = (
    'Xuất bản OTA chỉ phục vụ thử nghiệm đồ án; thiết bị vẫn giữ cơ chế khóa '
    'không tự cấp phát thuốc thực tế khi chưa xác minh đầy đủ cổng open-set và phần cứng.'
)


def _parse_ratio(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'Trường "{label}" phải là số thực trong [0, 1]')
    num = float(value)
    if not math.isfinite(num) or num < 0.0 or num > 1.0:
        raise ValueError(f'Trường "{label}" không hợp lệ ({num}); phải nằm trong [0, 1]')
    return num


def _pct(value: float) -> str:
    return f'{value * 100:.2f}%'


def _ncnn_stem(name: str) -> str | None:
    for suffix in ('.ncnn.param', '.ncnn.bin'):
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[: -len(suffix)]
    return None


def detect_bundle_kind(manifest: dict[str, Any]) -> Literal['production', 'demo']:
    raw = manifest.get('bundle_kind')
    if raw in ('production', 'demo'):
        return raw
    files = manifest.get('files')
    if isinstance(files, dict) and files:
        non_config = [name for name in files if name != 'config.json']
        if non_config and all(name.endswith('.stub') for name in non_config):
            return 'demo'
    return 'production'


def validate_manifest_evaluation(manifest: dict[str, Any]) -> None:
    """Kiem tra dinh dang bundle_kind va evaluation luc upload de chan du lieu hong (422)."""
    raw_kind = manifest.get('bundle_kind')
    if raw_kind is not None and raw_kind not in ('production', 'demo'):
        raise ValueError('Trường bundle_kind trong manifest.json chỉ nhận "production" hoặc "demo"')

    evaluation = manifest.get('evaluation')
    if evaluation is not None:
        if not isinstance(evaluation, dict):
            raise ValueError('Trường evaluation trong manifest.json phải là đối tượng JSON')

        sample_count = evaluation.get('sample_count')
        if sample_count is not None:
            if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 0:
                raise ValueError('evaluation.sample_count phải là số nguyên không âm')

        recognition = evaluation.get('recognition')
        if recognition is not None:
            if not isinstance(recognition, dict):
                raise ValueError('evaluation.recognition phải là đối tượng JSON')
            if recognition.get('accuracy') is not None:
                _parse_ratio(recognition['accuracy'], 'evaluation.recognition.accuracy')
            if recognition.get('macro_f1') is not None:
                _parse_ratio(recognition['macro_f1'], 'evaluation.recognition.macro_f1')
            per_class = recognition.get('per_class_f1')
            if per_class is not None:
                if not isinstance(per_class, dict):
                    raise ValueError('evaluation.recognition.per_class_f1 phải là đối tượng JSON')
                for cls_name, score in per_class.items():
                    _parse_ratio(score, f'evaluation.recognition.per_class_f1.{cls_name}')

        verifier = evaluation.get('verifier')
        if verifier is not None:
            if not isinstance(verifier, dict):
                raise ValueError('evaluation.verifier phải là đối tượng JSON')
            for field in (
                'known_correct_accept_rate',
                'known_wrong_accept_rate',
                'unknown_false_accept_rate',
            ):
                if verifier.get(field) is not None:
                    _parse_ratio(verifier[field], f'evaluation.verifier.{field}')

        fixed = evaluation.get('fixed_components')
        if fixed is not None and not isinstance(fixed, dict):
            raise ValueError('evaluation.fixed_components phải là đối tượng JSON')

    smoke_tests = manifest.get('smoke_tests')
    if smoke_tests is not None:
        if not isinstance(smoke_tests, list):
            raise ValueError('Trường smoke_tests trong manifest.json phải là mảng JSON')
        manifest_files = manifest.get('files') if isinstance(manifest.get('files'), dict) else {}
        for index, case in enumerate(smoke_tests):
            if not isinstance(case, dict):
                raise ValueError(f'smoke_tests[{index}] phải là đối tượng JSON')
            model_rel = case.get('model')
            input_rel = case.get('input')
            if not isinstance(model_rel, str) or not model_rel.strip():
                raise ValueError(f'smoke_tests[{index}] thiếu đường dẫn trường "model"')
            if not isinstance(input_rel, str) or not input_rel.strip():
                raise ValueError(f'smoke_tests[{index}] thiếu đường dẫn trường "input"')
            model_clean = model_rel.strip()
            input_clean = input_rel.strip()
            runtime = str(case.get('runtime') or 'onnx').strip().lower()
            if runtime == 'ncnn':
                stem = _ncnn_stem(model_clean)
                if stem is None:
                    raise ValueError(
                        f'smoke_tests[{index}].model phải là tệp .ncnn.param/.ncnn.bin (nhận "{model_clean}")'
                    )
                for half in (f'{stem}.ncnn.param', f'{stem}.ncnn.bin'):
                    if manifest_files and half not in manifest_files:
                        raise ValueError(
                            f'smoke_tests[{index}] thiếu tệp NCNN "{half}" trong manifest.files'
                        )
            elif runtime == 'onnx':
                if not model_clean.lower().endswith('.onnx'):
                    raise ValueError(
                        f'smoke_tests[{index}].model phải là tệp .onnx (nhận "{model_clean}")'
                    )
            else:
                raise ValueError(f'smoke_tests[{index}].runtime không hỗ trợ: "{runtime}"')
            if manifest_files and model_clean not in manifest_files:
                raise ValueError(
                    f'smoke_tests[{index}] trỏ tới tệp model "{model_clean}" không có trong manifest.files'
                )
            extra_inputs = case.get('extra_inputs') or []
            if not isinstance(extra_inputs, list):
                raise ValueError(f'smoke_tests[{index}].extra_inputs phải là mảng')
            data_refs = [input_clean, *[str(item).strip() for item in extra_inputs]]
            if case.get('expected_output'):
                data_refs.append(str(case['expected_output']).strip())
            for ref in data_refs:
                if not ref.lower().endswith('.npy'):
                    raise ValueError(f'smoke_tests[{index}].input phải là tệp .npy (nhận "{ref}")')
                if manifest_files and ref not in manifest_files:
                    raise ValueError(
                        f'smoke_tests[{index}] trỏ tới tệp input "{ref}" không có trong manifest.files'
                    )
            if 'atol' in case:
                atol = case['atol']
                if isinstance(atol, bool) or not isinstance(atol, (int, float)) or not math.isfinite(atol) or atol < 0:
                    raise ValueError(f'smoke_tests[{index}].atol phải là số không âm')
            if 'expected_shape' in case:
                shape = case['expected_shape']
                if (
                    not isinstance(shape, list)
                    or not shape
                    or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)
                ):
                    raise ValueError(f'smoke_tests[{index}].expected_shape phải là mảng số nguyên dương')
            if 'expected_class_index' in case:
                idx = case['expected_class_index']
                if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                    raise ValueError(
                        f'smoke_tests[{index}].expected_class_index phải là số nguyên không âm'
                    )


def _extract_recognition_summary(manifest: dict[str, Any]) -> tuple[QualityGateMetrics, dict[str, Any] | None]:
    evaluation = manifest.get('evaluation')
    if not isinstance(evaluation, dict):
        return QualityGateMetrics(), None

    rec = evaluation.get('recognition')
    if not isinstance(rec, dict):
        return QualityGateMetrics(), evaluation

    accuracy = _parse_ratio(rec['accuracy'], 'accuracy') if rec.get('accuracy') is not None else None
    macro_f1 = _parse_ratio(rec['macro_f1'], 'macro_f1') if rec.get('macro_f1') is not None else None

    per_class: dict[str, float] = {}
    if isinstance(rec.get('per_class_f1'), dict):
        for cls_name, score in rec['per_class_f1'].items():
            per_class[str(cls_name)] = _parse_ratio(score, f'per_class_f1.{cls_name}')

    per_class_support: dict[str, int] = {}
    if isinstance(rec.get('per_class_support'), dict):
        for cls_name, count in rec['per_class_support'].items():
            if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                per_class_support[str(cls_name)] = count

    min_label: str | None = None
    min_f1: float | None = None
    if per_class:
        min_label, min_f1 = min(per_class.items(), key=lambda item: item[1])

    raw_classes = evaluation.get('evaluated_classes')
    evaluated_classes = (
        [str(item) for item in raw_classes]
        if isinstance(raw_classes, list)
        else sorted(per_class.keys())
    )

    verifier = evaluation.get('verifier') if isinstance(evaluation.get('verifier'), dict) else {}
    verifier_status = str(verifier.get('status') or 'not_included')
    unknown_far = (
        _parse_ratio(verifier['unknown_false_accept_rate'], 'unknown_false_accept_rate')
        if verifier.get('unknown_false_accept_rate') is not None
        else None
    )

    fixed = evaluation.get('fixed_components')
    fixed_compatible: bool | None = None
    if isinstance(fixed, dict):
        fixed_compatible = all(
            isinstance(fixed.get(comp_name), dict) and fixed[comp_name].get('compatible') is True
            for comp_name in ('detector', 'defect')
        )

    sample_count = evaluation.get('sample_count')
    return (
        QualityGateMetrics(
            accuracy=accuracy,
            macro_f1=macro_f1,
            min_per_class_f1=min_f1,
            min_per_class_label=min_label,
            per_class_f1=per_class,
            per_class_support=per_class_support,
            evaluated_classes=evaluated_classes,
            sample_count=sample_count if isinstance(sample_count, int) else None,
            dataset_id=str(evaluation['dataset_id']).strip() if evaluation.get('dataset_id') else None,
            dataset_fingerprint=(
                str(evaluation['dataset_fingerprint']).strip()
                if evaluation.get('dataset_fingerprint')
                else None
            ),
            verifier_status=verifier_status,
            unknown_false_accept_rate=unknown_far,
            fixed_components_compatible=fixed_compatible,
        ),
        evaluation,
    )


def evaluate_quality_gate(
    *,
    manifest: dict[str, Any],
    release_status: ReleaseStatus,
    current_published_version: str | None,
    current_published_manifest: dict[str, Any] | None,
    settings: Settings,
) -> QualityGateResult:
    bundle_kind = detect_bundle_kind(manifest)
    deployment_scope = str(manifest.get('deployment_scope') or 'academic_experiment_only')
    is_rollback = release_status is ReleaseStatus.ARCHIVED
    reasons: list[str] = []
    warnings: list[str] = [ACADEMIC_SCOPE_WARNING]

    try:
        metrics, evaluation = _extract_recognition_summary(manifest)
    except ValueError as error:
        if is_rollback:
            warnings.append(
                f'Bản lưu trữ có báo cáo đánh giá không đọc được ({error}), nhưng vẫn cho phép rollback vì đã từng xuất bản.'
            )
            return QualityGateResult(
                status='demo' if bundle_kind == 'demo' else 'failed',
                bundle_kind=bundle_kind,
                deployment_scope=deployment_scope,
                publishable=True,
                is_rollback=True,
                reasons=[],
                warnings=warnings,
            )
        return QualityGateResult(
            status='demo' if bundle_kind == 'demo' else 'failed',
            bundle_kind=bundle_kind,
            deployment_scope=deployment_scope,
            publishable=False,
            is_rollback=False,
            reasons=[f'Báo cáo đánh giá không hợp lệ: {error}'],
            warnings=warnings,
        )

    # 1. Goi Demo: mac dinh chan chieu di len; luon cho phep rollback neu ban nay da tung xuat ban.
    if bundle_kind == 'demo':
        if is_rollback:
            warnings.append(
                'Bản Demo đã từng xuất bản trước đó — cho phép rollback (bỏ qua kiểm tra ngưỡng khi lùi phiên bản).'
            )
            return QualityGateResult(
                status='demo',
                bundle_kind='demo',
                deployment_scope=deployment_scope,
                publishable=True,
                is_rollback=True,
                metrics=metrics,
                reasons=[],
                warnings=warnings,
            )
        if settings.quality_gate_allow_demo_publish:
            warnings.append(
                'Đang bật WEB_QUALITY_GATE_ALLOW_DEMO_PUBLISH: cho phép xuất bản gói Demo chỉ để test LAN cô lập.'
            )
            return QualityGateResult(
                status='demo',
                bundle_kind='demo',
                deployment_scope=deployment_scope,
                publishable=True,
                is_rollback=False,
                metrics=metrics,
                reasons=[],
                warnings=warnings,
            )
        return QualityGateResult(
            status='demo',
            bundle_kind='demo',
            deployment_scope=deployment_scope,
            publishable=False,
            is_rollback=False,
            metrics=metrics,
            reasons=[
                'Gói Demo/stub bị chặn xuất bản theo mặc định (chỉ bật WEB_QUALITY_GATE_ALLOW_DEMO_PUBLISH=true khi test LAN cô lập).'
            ],
            warnings=warnings,
        )

    # 2. Kiem tra ket qua danh gia Recognition bat buoc (chi chan chieu di len, khong chan rollback).
    if evaluation is None or metrics.accuracy is None or metrics.macro_f1 is None or not metrics.per_class_f1:
        if is_rollback:
            warnings.append(
                'Bản lưu trữ thiếu báo cáo đánh giá (có thể phát hành trước khi có Quality Gate) — vẫn cho phép rollback vì đã từng xuất bản.'
            )
            return QualityGateResult(
                status='failed',
                bundle_kind='production',
                deployment_scope=deployment_scope,
                publishable=True,
                is_rollback=True,
                metrics=metrics,
                reasons=[],
                warnings=warnings,
            )
        reasons.append(
            'Thiếu kết quả đánh giá mô hình Recognition (cần đầy đủ accuracy, macro_f1 và per_class_f1 trong manifest.json).'
        )
        return QualityGateResult(
            status='failed',
            bundle_kind='production',
            deployment_scope=deployment_scope,
            publishable=False,
            is_rollback=False,
            metrics=metrics,
            reasons=reasons,
            warnings=warnings,
        )

    manifest_files = manifest.get('files') if isinstance(manifest.get('files'), dict) else {}
    rec_raw = evaluation.get('recognition') if isinstance(evaluation.get('recognition'), dict) else {}
    rec_file = rec_raw.get('model_file')
    rec_sha = str(rec_raw.get('model_sha256') or '').strip().lower() or None
    if not isinstance(rec_file, str) or not rec_file.strip():
        reasons.append(
            'Thiếu đường dẫn tệp mô hình Recognition (evaluation.recognition.model_file) để đối chiếu SHA-256.'
        )
    else:
        rec_file_clean = rec_file.strip()
        declared_rec_sha = str(manifest_files.get(rec_file_clean, '')).removeprefix('sha256:').strip().lower()
        if not declared_rec_sha:
            reasons.append(f'Tệp mô hình Recognition "{rec_file_clean}" không có trong manifest.files.')
        elif not rec_sha:
            reasons.append(
                'Thiếu mã SHA-256 mô hình Recognition (evaluation.recognition.model_sha256) trong báo cáo đánh giá.'
            )
        elif rec_sha != declared_rec_sha:
            reasons.append('SHA-256 mô hình Recognition trong báo cáo đánh giá không khớp tệp trong gói.')

    # 3. Kiem tra nguong Recognition (cau hinh qua .env).
    # Tap danh gia nho thi 1 loi da lam tut % rat manh: noi long co kiem soat thay vi chan het.
    sample_count = metrics.sample_count
    small_eval = sample_count is not None and 0 < sample_count < settings.quality_gate_min_eval_samples
    if metrics.accuracy < settings.quality_gate_min_recognition_accuracy:
        errors = round((1.0 - metrics.accuracy) * sample_count) if small_eval else None
        if small_eval and errors is not None and errors <= 1:
            warnings.append(
                f'Recognition Accuracy {_pct(metrics.accuracy)} ({errors}/{sample_count} mẫu sai) dưới ngưỡng '
                f'{_pct(settings.quality_gate_min_recognition_accuracy)}, nhưng tập đánh giá nhỏ '
                f'(< {settings.quality_gate_min_eval_samples} mẫu) nên cho phép sai 1 mẫu.'
            )
        else:
            reasons.append(
                f'Recognition Accuracy đạt {_pct(metrics.accuracy)}, thấp hơn ngưỡng tối thiểu {_pct(settings.quality_gate_min_recognition_accuracy)}.'
            )
    if metrics.macro_f1 < settings.quality_gate_min_recognition_macro_f1:
        message = (
            f'Recognition Macro F1 đạt {_pct(metrics.macro_f1)}, thấp hơn ngưỡng tối thiểu {_pct(settings.quality_gate_min_recognition_macro_f1)}'
        )
        if small_eval:
            warnings.append(f'{message} — chỉ cảnh báo vì tập đánh giá nhỏ ({sample_count} mẫu).')
        else:
            reasons.append(f'{message}.')
    failing_classes: list[str] = []
    small_classes: list[str] = []
    for cls, score in sorted(metrics.per_class_f1.items()):
        if score >= settings.quality_gate_min_per_class_f1:
            continue
        support = metrics.per_class_support.get(cls)
        label = f'{cls} ({_pct(score)}' + (f', {support} mẫu)' if support is not None else ')')
        # Thieu so mau (goi cu) thi xu ly nghiem nhu truoc.
        if support is not None and support < settings.quality_gate_min_class_support:
            small_classes.append(label)
        else:
            failing_classes.append(label)
    if failing_classes:
        reasons.append(
            f'Có lớp thuốc có Per-class F1 thấp hơn {_pct(settings.quality_gate_min_per_class_f1)}: {", ".join(failing_classes[:6])}.'
        )
    if small_classes:
        warnings.append(
            f'Lớp có F1 thấp hơn {_pct(settings.quality_gate_min_per_class_f1)} nhưng có ít hơn '
            f'{settings.quality_gate_min_class_support} mẫu đánh giá (chưa đủ tin cậy để chặn): {", ".join(small_classes[:6])}. '
            'Nên bổ sung ảnh mẫu cho các lớp này.'
        )

    # 4. Dam bao danh gia tren ca lop cu va lop moi (tranh quen lop).
    if evaluation.get('includes_previous_classes') is False:
        reasons.append('Báo cáo đánh giá chưa bao gồm các lớp thuốc cũ (nguy cơ quên lớp đã học).')

    supported_targets = [
        str(t).strip()
        for t in (manifest.get('supported_targets') or [])
        if str(t).strip()
    ]
    if supported_targets:
        evaluated_set = set(metrics.per_class_f1.keys()) | set(metrics.evaluated_classes)
        missing_targets = [t for t in supported_targets if t not in evaluated_set]
        if missing_targets:
            reasons.append(
                f'Chưa có kết quả đánh giá cho các lớp thuốc đã khai báo: {", ".join(missing_targets[:6])}.'
            )

    if (
        not is_rollback
        and release_status is not ReleaseStatus.PUBLISHED
        and current_published_manifest is not None
        and detect_bundle_kind(current_published_manifest) == 'production'
    ):
        prev_targets = [
            str(t).strip()
            for t in (current_published_manifest.get('supported_targets') or [])
            if str(t).strip()
        ]
        if prev_targets and supported_targets:
            dropped_targets = [t for t in prev_targets if t not in set(supported_targets)]
            if dropped_targets:
                reasons.append(
                    f'Bản mới bị thiếu lớp thuốc cũ so với bản đang chạy: {", ".join(dropped_targets[:6])}.'
                )

    # 5. Kiem tra Detector va Defect co dinh (SHA-256 & tuong thich — KHONG bo qua im lang khi thieu).
    fixed_raw = evaluation.get('fixed_components')
    if not isinstance(fixed_raw, dict):
        reasons.append(
            'Thiếu thông tin kiểm tra thành phần cố định (detector, defect) trong evaluation.fixed_components.'
        )
    else:
        prev_fixed = (
            current_published_manifest.get('evaluation', {}).get('fixed_components', {})
            if isinstance(current_published_manifest, dict)
            and isinstance(current_published_manifest.get('evaluation'), dict)
            else {}
        )
        for comp_name in ('detector', 'defect'):
            comp = fixed_raw.get(comp_name)
            if comp is None:
                reasons.append(
                    f'Thiếu kết quả kiểm tra mô hình cố định "{comp_name}" trong evaluation.fixed_components.'
                )
                continue
            if not isinstance(comp, dict):
                reasons.append(f'Thông tin thành phần cố định "{comp_name}" không hợp lệ.')
                continue
            comp_file = comp.get('file')
            comp_sha = str(comp.get('sha256') or '').strip().lower()
            is_compatible = comp.get('compatible') is True
            if not is_compatible:
                note = comp.get('note') or 'không tương thích'
                reasons.append(f'Mô hình cố định {comp_name} không tương thích: {note}.')
            if not isinstance(comp_file, str) or not comp_file.strip():
                if is_compatible:
                    reasons.append(
                        f'Thiếu đường dẫn tệp mô hình cố định "{comp_name}" để đối chiếu SHA-256.'
                    )
            else:
                comp_file_clean = comp_file.strip()
                declared_sha = str(manifest_files.get(comp_file_clean, '')).removeprefix('sha256:').strip().lower()
                if not declared_sha:
                    reasons.append(f'Thiếu tệp mô hình cố định {comp_name} ("{comp_file_clean}") trong gói.')
                elif not comp_sha:
                    if is_compatible:
                        reasons.append(
                            f'Thiếu mã SHA-256 của mô hình cố định "{comp_name}" trong báo cáo đánh giá.'
                        )
                elif comp_sha != declared_sha:
                    reasons.append(f'SHA-256 của mô hình cố định {comp_name} không khớp với manifest.files.')
            if (
                isinstance(prev_fixed, dict)
                and isinstance(prev_fixed.get(comp_name), dict)
                and prev_fixed[comp_name].get('sha256')
                and comp_sha
                and str(prev_fixed[comp_name]['sha256']).lower() != comp_sha
            ):
                warnings.append(
                    f'Trọng số cố định "{comp_name}" đã đổi SHA-256 so với bản đang xuất bản — cần chắc chắn đây là thay đổi có chủ đích.'
                )

    # 6. Kiem tra Verifier khi Recognition thay doi.
    has_verifier_file = any('verifier' in name.lower() for name in manifest_files)
    verifier_raw = evaluation.get('verifier') if isinstance(evaluation.get('verifier'), dict) else {}
    verifier_status = str(verifier_raw.get('status') or 'not_included')
    if has_verifier_file or verifier_status != 'not_included':
        if verifier_status != 'validated':
            reasons.append(
                'Gói có chứa Verifier nhưng chưa được đánh giá lại hoặc không tương thích sau khi Recognition thay đổi.'
            )
        src_sha = str(verifier_raw.get('source_recognition_sha256') or '').strip().lower() or None
        if rec_sha and src_sha != rec_sha:
            reasons.append(
                'Verifier không khớp SHA-256 với trọng số Recognition mới (cần re-extract feature và cập nhật lại Verifier).'
            )
        num_classes = verifier_raw.get('num_classes')
        if supported_targets and num_classes != len(supported_targets):
            reasons.append(
                f'Số lớp của Verifier ({num_classes}) không khớp số lớp thuốc của gói ({len(supported_targets)}).'
            )
        if (
            verifier_raw.get('known_correct_accept_rate') is None
            or verifier_raw.get('known_wrong_accept_rate') is None
        ):
            reasons.append('Thiếu chỉ số xác minh của Verifier (known_correct_accept_rate / known_wrong_accept_rate).')
        if settings.quality_gate_max_unknown_far is not None:
            if metrics.unknown_false_accept_rate is None:
                reasons.append('Thiếu chỉ số unknown_false_accept_rate của Verifier theo cấu hình hệ thống.')
            elif metrics.unknown_false_accept_rate > settings.quality_gate_max_unknown_far:
                reasons.append(
                    f'Tỷ lệ lọt thuốc lạ của Verifier ({_pct(metrics.unknown_false_accept_rate)}) vượt ngưỡng cho phép ({_pct(settings.quality_gate_max_unknown_far)}).'
                )
    else:
        if verifier_raw.get('identity_gate_validated') is True:
            reasons.append(
                'Không được bật identity_gate_validated=true khi gói không kèm Verifier đã được kiểm chứng.'
            )
        warnings.append(
            'Gói chỉ cập nhật Recognition closed-set (không kèm Verifier open-set); cổng thả viên tự động giữ ở trạng thái khóa.'
        )

    # 6b. Kiem tra smoke_tests (ONNX + .npy) cho goi production de self_test.py tren Pi xac minh suy luan.
    if settings.quality_gate_require_smoke_tests:
        smoke_tests = manifest.get('smoke_tests')
        if not isinstance(smoke_tests, list) or len(smoke_tests) == 0:
            reasons.append(
                'Gói production thiếu smoke_tests (cần ít nhất 1 ca kiểm thử ONNX + tệp mẫu .npy trong manifest.json để Raspberry Pi xác minh suy luận trước khi đổi symlink).'
            )
        elif isinstance(rec_file, str) and rec_file.strip():
            rec_file_clean = rec_file.strip()
            if not any(
                isinstance(case, dict) and str(case.get('model') or '').strip() == rec_file_clean
                for case in smoke_tests
            ):
                reasons.append(
                    f'Các ca smoke_tests chưa kiểm thử đúng tệp mô hình Recognition "{rec_file_clean}".'
                )

    # 7. So sanh voi ban dang PUBLISHED (Champion vs Challenger).
    comparison_comparable: bool | None = None
    delta: QualityGateDelta | None = None
    if (
        release_status is not ReleaseStatus.PUBLISHED
        and current_published_manifest is not None
        and current_published_version is not None
    ):
        try:
            pub_metrics, _ = _extract_recognition_summary(current_published_manifest)
        except ValueError:
            pub_metrics = QualityGateMetrics()

        if pub_metrics.macro_f1 is not None and pub_metrics.accuracy is not None:
            if (
                metrics.dataset_fingerprint
                and pub_metrics.dataset_fingerprint
                and metrics.dataset_fingerprint == pub_metrics.dataset_fingerprint
            ):
                comparison_comparable = True
                delta_acc = round(metrics.accuracy - pub_metrics.accuracy, 6)
                delta_f1 = round(metrics.macro_f1 - pub_metrics.macro_f1, 6)
                delta_min_f1 = (
                    round(metrics.min_per_class_f1 - pub_metrics.min_per_class_f1, 6)
                    if metrics.min_per_class_f1 is not None and pub_metrics.min_per_class_f1 is not None
                    else None
                )
                delta = QualityGateDelta(
                    baseline_version=current_published_version,
                    accuracy=delta_acc,
                    macro_f1=delta_f1,
                    min_per_class_f1=delta_min_f1,
                )
                # Cho phep rollback ARCHIVED ma khong bi chan boi so sanh voi ban dang loi.
                if not is_rollback and delta_f1 < -(settings.quality_gate_max_macro_f1_drop + 1e-12):
                    reasons.append(
                        f'Recognition Macro F1 giảm {_pct(abs(delta_f1))} so với bản đang chạy v{current_published_version} '
                        f'(vượt mức dao động tối đa {_pct(settings.quality_gate_max_macro_f1_drop)} trên cùng tập test).'
                    )
            else:
                comparison_comparable = False
                warnings.append(
                    f'Khác tập kiểm thử so với bản đang chạy v{current_published_version} — không tính chênh lệch (delta) trực tiếp.'
                )

    passed = len(reasons) == 0
    if is_rollback and not passed:
        # Gate chan duong di len, khong chan duong di lui ve ban da tung xuat ban.
        warnings.append(
            'Cho phép rollback về bản lưu trữ dù không đạt bộ ngưỡng hiện tại: ' + '; '.join(reasons)
        )
        return QualityGateResult(
            status='failed',
            bundle_kind='production',
            deployment_scope=deployment_scope,
            publishable=True,
            is_rollback=True,
            comparison_comparable=comparison_comparable,
            metrics=metrics,
            delta=delta,
            reasons=[],
            warnings=warnings,
        )

    return QualityGateResult(
        status='passed' if passed else 'failed',
        bundle_kind='production',
        deployment_scope=deployment_scope,
        publishable=passed,
        is_rollback=is_rollback,
        comparison_comparable=comparison_comparable,
        metrics=metrics,
        delta=delta,
        reasons=reasons,
        warnings=warnings,
    )
