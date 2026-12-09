"""Cau hinh backend; doc tu bien moi truong hoac file .env o web/."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# web/backend/app/config.py -> web/backend -> web -> repo root
BACKEND_DIR = Path(__file__).resolve().parents[1]
WEB_DIR = BACKEND_DIR.parent
PROJECT_ROOT = WEB_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=WEB_DIR / '.env',
        env_prefix='WEB_',
        extra='ignore',
    )

    app_name: str = 'Quan ly may dem va loai vien thuoc'
    database_url: str = f'sqlite:///{BACKEND_DIR / "quanly.db"}'
    cors_origins: str = 'http://localhost:5173'

    # Khoa ky JWT. Khong co gia tri mac dinh: thieu thi backend khong khoi dong,
    # de khong ai vo tinh chay that voi mot khoa doan duoc.
    secret_key: str

    access_token_minutes: int = 30
    # Token trung gian giua buoc mat khau va buoc ma TOTP; co doi song ngan.
    mfa_token_minutes: int = 5

    # Bat / tat buoc ma TOTP khi dang nhap. Tat (false) CHI de chay thu khi lam:
    # dang nhap bang mat khau la vao luon. Ban chay that phai de true.
    mfa_enabled: bool = True

    # Ten hien o ung dung sinh ma (Google Authenticator, Aegis...).
    totp_issuer: str = 'May dem vien thuoc'
    # So buoc thoi gian 30 giay chap nhan lech dong ho hai phia.
    totp_valid_window: int = 1

    # Chi phi bam mat khau. Ha xuong trong kiem thu de bo test khong cham.
    bcrypt_rounds: int = 12

    max_failed_attempts: int = 5
    lockout_minutes: int = 15
    recovery_code_count: int = 8

    # --- ThingsBoard ---
    # Tat mac dinh: khong co instance thi backend van chay binh thuong.
    thingsboard_enabled: bool = False
    thingsboard_base_url: str = ''
    thingsboard_device_token: str = ''
    thingsboard_timeout_seconds: float = 3.0

    # --- May dem (Raspberry Pi) ---
    # Dia chi API cua Pi, vd http://10.45.254.195:5000. De trong = khong goi may,
    # doi trang thai me nhu cu. Xem hardware-pi4/API.md.
    machine_url: str = ''
    machine_timeout_seconds: float = 5.0
    # Bi mat chia se cho endpoint nhan lenh tu dashboard. De trong = tat han.
    thingsboard_command_secret: str = ''

    # Duong dan sang nhanh AI trong cung repo.
    model_dir: Path = PROJECT_ROOT / 'model'
    pipeline_runs_dir: Path = PROJECT_ROOT / 'model' / 'runs' / 'pipeline'

    # Anh mau cho lan train tiep theo. Can toi thieu hai goc chup cho mot mau.
    target_images_dir: Path = PROJECT_ROOT / 'data' / 'target-images'

    # Anh chot ket qua tung khay may dem gui len (moi me mot thu muc). Khong commit.
    tray_images_dir: Path = PROJECT_ROOT / 'data' / 'tray-images'
    max_tray_image_bytes: int = 5 * 1024 * 1024
    min_target_images: int = 2
    max_target_image_bytes: int = 10 * 1024 * 1024

    # Kho luu goi model OTA (.tar.gz) de phat hanh cho Raspberry Pi.
    model_releases_dir: Path = BACKEND_DIR / 'storage' / 'releases'
    max_model_bundle_bytes: int = 500 * 1024 * 1024

    # Cong chat luong xuat ban model Recognition (Publish Quality Gate).
    # Tat ca co the cau hinh qua web/.env voi tien to WEB_.
    # Chi CHAN khi Accuracy duoi muc san (model ro rang hong). Cac muc "recommended" chi canh bao,
    # vi admin tu bam Publish va OTA co rollback A/B.
    # Muc khuyen nghi dat theo validation VAIPE11 (comparison.json, 12/2026):
    #   DINOv2-S 98.1% / macro 95.7% / lop thap nhat 78.6%
    #   ConvNeXt-Nano 97.5% / 95.2% / 83.3%; ConvNeXt-Femto 97.2% / 94.2% / 80.4%
    quality_gate_min_recognition_accuracy: float = 0.80
    quality_gate_recommended_accuracy: float = 0.95
    quality_gate_recommended_macro_f1: float = 0.93
    quality_gate_recommended_per_class_f1: float = 0.75
    # Tap danh gia it hon so mau nay -> canh bao so lieu chi mang tinh tham khao.
    quality_gate_min_eval_samples: int = 30
    # Dao dong toi da 0.5 diem phan tram (= 0.005) cho Macro F1 khi cung tap test.
    quality_gate_max_macro_f1_drop: float = 0.005
    # Tuy chon: nguong toi da unknown_false_accept_rate khi goi co kem Verifier.
    quality_gate_max_unknown_far: float | None = None
    # Mac dinh chan xuat ban goi Demo; chi bat khi test LAN co lap.
    quality_gate_allow_demo_publish: bool = False
    # Ban moi thieu lop thuoc so voi ban dang chay tren Pi (do chon thuoc khi train):
    # true = cho xuat ban nhung admin phai xac nhan; false = chan han.
    quality_gate_allow_dropped_targets: bool = True
    # Bat buoc goi production phai co it nhat 1 ca smoke_tests (.onnx + .npy) de Pi tu kiem thu suy luan.
    quality_gate_require_smoke_tests: bool = True

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(',') if origin.strip()]

    @property
    def decision_simulator_path(self) -> Path:
        return self.model_dir / 'src' / 'common' / 'decision_simulator.py'


@lru_cache
def get_settings() -> Settings:
    return Settings()
