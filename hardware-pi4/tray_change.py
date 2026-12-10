"""Khay có đổi không (đợi khay yên, hoặc đổi trong lúc predict): chỉ tính khi có một vùng khác biệt liền khối to cỡ viên thuốc.

Quạt làm khay rung / sáng nhấp nháy chỉ tạo viền mỏng và chấm lẻ rải rác; đếm tổng số điểm ảnh khác
(MotionGate, 0,1% = 19 điểm) thì các chấm đó cộng lại vẫn vượt ngưỡng và máy predict lại mãi.
Ảnh so sánh là ảnh xám thu nhỏ (160x120) của MotionGate."""
import cv2
import numpy as np

PILL_RATIO = 0.5    # vùng đổi >= nửa hộp bao viên nhỏ nhất đang thấy
MIN_PIXELS = 30     # sàn (điểm ảnh 160x120): khay trống, hoặc hộp bé bất thường


def largest_changed_blob(current, other, pixel_threshold, max_shift=8):
    """Diện tích vùng khác biệt liền khối lớn nhất, đã bù độ sáng chung và dịch chuyển nhỏ của camera."""
    def largest(reference):
        diff = current.astype(np.int16) - reference.astype(np.int16)
        diff -= int(np.median(diff))
        mask = (np.abs(diff) > pixel_threshold).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # bỏ viền mỏng, chấm lẻ
        return mask

    def area(mask):
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        return int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0

    best = area(largest(other))
    if best:
        (dx, dy), _ = cv2.phaseCorrelate(other.astype(np.float32), current.astype(np.float32))
        if max(abs(dx), abs(dy)) <= max_shift:
            height, width = other.shape
            moved = cv2.warpAffine(other, np.float32([[1, 0, dx], [0, 1, dy]]), (width, height),
                                   borderMode=cv2.BORDER_REPLICATE)
            mx, my = int(np.ceil(abs(dx))), int(np.ceil(abs(dy)))
            best = min(best, area(largest(moved)[my:height - my, mx:width - mx]))
    return best


def pill_change_limit(objects, frame_shape, small_size):
    """Ngưỡng (điểm ảnh của ảnh thu nhỏ) suy từ viên nhỏ nhất máy vừa thấy. bbox = [x, y, rộng, cao]."""
    height, width = frame_shape[:2]
    areas = [o["bbox"][2] * o["bbox"][3] for o in objects]
    smallest = min(areas) * small_size[0] / width * small_size[1] / height if areas else 0
    return max(MIN_PIXELS, PILL_RATIO * smallest)


def use_pill_sized_changes(gate, limit):
    """Cho MotionGate chỉ coi là "đổi" khi có vùng liền khối >= limit() điểm ảnh (thay cho đếm 0,1% điểm rải rác).
    changed_fraction trả 1.0 (đổi) hoặc 0.0 (yên) nên hai ngưỡng tỉ lệ sẵn có của gate vẫn dùng được."""
    gate.changed_fraction = lambda current, other: float(
        largest_changed_blob(current, other, gate.pixel_threshold) >= limit())
    return gate
