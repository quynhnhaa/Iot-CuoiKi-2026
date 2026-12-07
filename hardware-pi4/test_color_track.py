"""Kiểm thử bộ ước lượng lệch màu (color_track.py), không cần camera.

Chạy:  .venv/bin/python test_color_track.py
"""
import numpy as np

import color_track as ct

rng = np.random.default_rng(0)
H = W = 1080


def scene():
    """Cảnh giả: nền khay nâu xám có vân, thành khay xanh dương ở 2 mép."""
    img = np.empty((H, W, 3), np.float32)
    img[:] = (70, 78, 84)                                    # BGR nền khay
    img += rng.normal(0, 6, img.shape)
    img[:, :120] = (190, 120, 60)                            # thành khay xanh dương
    img[:, -120:] = (190, 120, 60)
    return np.clip(img, 0, 255)


def pills(img, frac, color=(60, 120, 230)):
    img = img.copy()
    area = 0
    while area < frac * H * W:
        x, y = rng.integers(0, W - 120), rng.integers(0, H - 60)
        img[y:y + 60, x:x + 120] = color
        area += 7200
    return img


def light(img, r=1.0, b=1.0, k=1.0):
    """Đèn đổi màu (r, b) và độ sáng (k), qua đường cong gamma như ảnh camera."""
    lin = (img / 255) ** 2.2 * k
    lin[..., 2] *= r
    lin[..., 0] *= b
    return np.clip(lin ** (1 / 2.2) * 255, 0, 255)


def cast(img, ref):
    return ct.estimate_cast(ct.small(img), ct.small(ref), ct.center_mask())


def close(e, r, b, tol=0.03):
    return e is not None and abs(e[0] / r - 1) < tol and abs(e[1] / b - 1) < tol


base = scene()
g = 1 / 2.2                                               # lệch sau gamma = lệch đèn ^ (1/2.2)
CASES = [
    ("ánh sáng không đổi", cast(base, base), lambda e: close(e, 1, 1)),
    ("tối đi một nửa", cast(light(base, k=0.5), base), lambda e: close(e, 1, 1)),
    ("đèn ngả đỏ x1.6", cast(light(base, r=1.6), base), lambda e: close(e, 1.6 ** g, 1)),
    ("đèn ngả xanh dương x1.5", cast(light(base, b=1.5), base), lambda e: close(e, 1, 1.5 ** g)),
    ("30% khung bị thuốc phủ", cast(pills(base, .3), base), lambda e: close(e, 1, 1)),
    ("30% thuốc + đèn đỏ x1.6", cast(light(pills(base, .3), r=1.6), base), lambda e: close(e, 1.6 ** g, 1)),
    ("75% khung bị thuốc phủ -> không đo (giữ gain)", cast(pills(base, .75), base), lambda e: e is None),
    ("đèn lệch cực mạnh, kênh đỏ gần 0 -> vẫn đo, ra lệch lớn",
     cast(light(base, r=0.02), base), lambda e: e is not None and e[0] < 0.4),
]
fail = 0
for name, e, ok in CASES:
    good = ok(e)
    fail += not good
    print(("✔ " if good else "✘ ") + f"{name:55s} " +
          ("không đo được" if e is None else f"đỏ x{e[0]:.3f}  xanh dương x{e[1]:.3f}  tin cậy {e[2]:.0%}"))

# corrected_gains: luôn bù đúng chiều, mỗi lần không đổi quá 25%
r, b = ct.corrected_gains(1.6, 1.6, (3.0, 0.5), 0.3, 8.0)
good = 1.6 / 1.25 - 1e-9 <= r < 1.6 and 1.6 < b <= 1.6 * 1.25 + 1e-9
fail += not good
print(("✔ " if good else "✘ ") + f"bù đúng chiều, giới hạn 25%/lần: (1.6,1.6) lệch (3.0,0.5) -> ({r:.3f},{b:.3f})")
print("TẤT CẢ ĐẠT" if not fail else f"{fail} MỤC KHÔNG ĐẠT")
raise SystemExit(1 if fail else 0)
