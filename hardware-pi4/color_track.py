"""Ước lượng ánh sáng đổi màu bao nhiêu, so với ảnh mốc chụp lúc bấm "Khoá bằng giấy trắng".

Ý tưởng: nền khay, thành khay... không đổi màu theo thuốc. Ánh sáng ngả đỏ thì MỌI điểm ảnh cùng ngả đỏ
một tỉ lệ như nhau. So từng điểm ảnh với ảnh mốc rồi lấy TRUNG VỊ -> ra độ lệch của ánh sáng;
vài viên thuốc mới rơi vào (khác ảnh mốc) chỉ là số ít điểm nên không làm lệch trung vị.

Không phụ thuộc camera / GPIO nên kiểm thử riêng được (xem test_color_track.py).
"""
import cv2
import numpy as np

REF_SIZE = (64, 64)          # ảnh mốc thu nhỏ (rộng, cao)
MIN_VALID = 0.25             # cần ít nhất 25% điểm ảnh đo được (ảnh mốc không quá tối / cháy sáng)
MIN_AGREE = 0.40             # và ít nhất 40% điểm cùng lệch như nhau (còn lại là thuốc / vật lạ)
AGREE_TOL = 0.12             # "cùng lệch" = trong ±12% so với trung vị
EXTREME = 1.5                # lệch quá 1.5 lần: vẫn tin trung vị dù ít điểm "cùng lệch"
                             # (kênh gần 0 thì nhiễu lớn; thuốc không thể làm cả khung lệch như vậy)
EPS = 2.0                    # cộng vào mỗi kênh trước khi chia: kênh gần 0 không bị chia cho 0 / nhiễu quá lớn


def small(bgr):
    """Thu nhỏ ảnh BGR về REF_SIZE, kiểu float32."""
    return cv2.resize(bgr, REF_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)


def center_mask(frac=1 / 3):
    """Mặt nạ bỏ vùng giữa (chỗ đặt giấy trắng lúc khoá; sau đó giấy được lấy ra)."""
    w, h = REF_SIZE
    m = np.ones((h, w), bool)
    y0, y1 = round(h * (0.5 - frac / 2)), round(h * (0.5 + frac / 2))
    x0, x1 = round(w * (0.5 - frac / 2)), round(w * (0.5 + frac / 2))
    m[y0:y1, x0:x1] = False
    return m


def estimate_cast(cur, ref, mask=None):
    """So ảnh hiện tại với ảnh mốc (cả hai từ small()).

    Trả về (r, b, agree) hoặc None nếu không đo được.
      r = đỏ/xanh lá hiện tại chia cho lúc mốc. 1.0 = như mốc, 1.3 = ngả đỏ 30%.
      b = tương tự cho xanh dương.
      agree = tỉ lệ điểm ảnh cùng lệch như trung vị (độ tin cậy).
    Độ sáng chung đổi (đèn mạnh / yếu hơn) không ảnh hưởng vì chỉ so tỉ lệ giữa các kênh.
    """
    if mask is None:
        mask = np.ones(cur.shape[:2], bool)
    # Chỉ đòi hỏi ẢNH MỐC đủ sáng ở cả 3 kênh. Ảnh hiện tại được phép có kênh gần 0
    # (đèn lệch mạnh) - chính lúc đó cần bù nhất.
    valid = (mask & (ref[..., 1] > 15) & (ref[..., 2] > 6) & (ref[..., 0] > 6)
             & (cur.max(axis=-1) < 250) & (ref.max(axis=-1) < 250) & (cur[..., 1] > 6))
    n = int(mask.sum())
    if n == 0 or valid.sum() < MIN_VALID * n:
        return None
    c, r = cur[valid] + EPS, ref[valid] + EPS
    g = c[:, 1] / r[:, 1]
    cr = (c[:, 2] / r[:, 2]) / g
    cb = (c[:, 0] / r[:, 0]) / g
    mr, mb = float(np.median(cr)), float(np.median(cb))
    agree = float(np.mean((np.abs(cr / mr - 1) < AGREE_TOL) & (np.abs(cb / mb - 1) < AGREE_TOL)))
    extreme = max(mr, 1 / mr, mb, 1 / mb) > EXTREME
    if agree < MIN_AGREE and not (extreme and valid.sum() >= 0.5 * n):
        return None
    return mr, mb, agree


def corrected_gains(red_gain, blue_gain, cast, lo, hi, step=0.35, max_change=1.25):
    """Gain mới để bù độ lệch `cast` (r, b).

    Đo trên camera thật: ma trận màu + đường cong sáng + độ bão hoà làm ảnh lệch ~2.5 lần so với
    thay đổi gain -> mỗi lần chỉ bù theo mũ `step` (~1/2.5) và mỗi lần gain đổi không quá
    `max_change` lần, để không vượt đích rồi dao động.
    """
    def one(gain, x):
        f = min(max_change, max(1 / max_change, x ** -step))
        return min(hi, max(lo, gain * f))
    return one(red_gain, cast[0]), one(blue_gain, cast[1])
